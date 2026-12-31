"""Figures for analysis/input_zones.py, and its check across solutions. Run through it."""
import _path  # noqa: F401
import os, sys
import numpy as np
from input_zones import (Zones, DRIVES, CTL, NICE, NEAR, FAR, ROOT, bands, ctl_range,
                         distance_numbers, zone_numbers, switch)

INK, INK2, GRID, BAND = "#191919", "#666666", "#e5e5e5", "#d9d9d9"
FIT, C2, C3 = "#257de0", "#f47230", "#00b894"
DB = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 120), (120, 400)]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 9.5,
                         "axes.titlecolor": INK, "figure.facecolor": "white"})
    return plt


def _save(fig, a, stem, tag):
    os.makedirs(a.figs, exist_ok=True)
    p = os.path.join(a.figs, f"{stem}_{tag}.png")
    fig.savefig(p, dpi=170, facecolor="white", bbox_inches="tight")
    print(f"  wrote {os.path.relpath(p, ROOT)}")


def _line(ax, x, v, label=True):
    """v (drive, x): the fitted line over the range of the six controls"""
    lo, hi = ctl_range(v)
    ax.fill_between(x, lo, hi, color=BAND, lw=0, label="six controls (range)" if label else None)
    ax.plot(x, v[0], color=FIT, lw=2, marker="o", ms=5, mec="white", mew=0.8,
            label="fitted input" if label else None)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)


def fig_distance(a, z):
    plt = _plt()
    d = distance_numbers(z); sw = switch(z.tag, float(z.tau))
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    _line(ax[0], z.hz, d["mean"])
    ax[0].plot(z.hz, d["mean"][1], color=INK2, lw=1, ls=":", label="independent inputs")
    ax[0].set_title("Mean distance of contributing pieces", loc="left"); ax[0].set_ylabel("mm (median patch)")
    ax[0].axhline(np.median(z.D.mean(0)), color=INK2, lw=0.8, ls="--")
    ax[0].text(z.hz[-1], np.median(z.D.mean(0)) + 1, "all pieces, equal weight", ha="right", fontsize=7.5, color=INK2)
    ax[0].set_ylim(50, 120); ax[0].legend(frameon=False, fontsize=7.5, loc="lower right", ncol=3, columnspacing=0.8, handlelength=1.4)
    for k, t, x in ((1, f"Share from pieces within {NEAR:.0f} mm", "near"), (2, f"Share from pieces beyond {FAR:.0f} mm", "far")):
        _line(ax[k], z.hz, 100 * d[x]); ax[k].set_title(t, loc="left"); ax[k].set_ylabel("% of contributions"); ax[k].set_ylim(0, 100)
    _line(ax[3], z.hz, 100 * d["opposing"]); ax[3].set_ylim(0, 50)
    ax[3].set_title("Share pushing against the net flow", loc="left"); ax[3].set_ylabel("% of contributions (median patch)")
    for x in ax:
        x.set_xscale("log"); x.set_xlabel("frequency (Hz)")
        if np.isfinite(sw): x.axvline(sw, color=INK2, lw=0.8, ls="--")
    if np.isfinite(sw): ax[3].text(sw * 1.05, 2, f"switch\n({sw:.3f} Hz)", fontsize=7.5, color=INK2)
    fig.tight_layout(); _save(fig, a, "distance", z.tag); plt.close(fig)


def fig_maps(a, z):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.tri import Triangulation
    from mesh_cache import load_cortex
    from render_regimes import _proj
    plt = _plt()
    c = load_cortex("fsaverage5", verbose=False)
    lab = np.asarray(np.load(os.path.join(ROOT, "results", f"xspec_{z.tag}.npz"), allow_pickle=True)["labels"])
    nm, G, _ = z.groups("path")
    _, signed = z.share("path")
    cm = LinearSegmentedColormap.from_list("d", ("#c2362f", "#f0a59c", "#ececea", "#93bdf0", "#1b62b5"))
    views = _proj(c.V, c.F, views=((8, 180, "lateral"), (8, 0, "medial")))
    vmax = 0.4
    fig, axs = plt.subplots(len(nm), 4, figsize=(13, 2.35 * len(nm)), gridspec_kw=dict(hspace=0.02, wspace=0.02))
    for g, n in enumerate(nm):
        here = np.isin(lab, np.flatnonzero(G[g])).astype(float)
        for bi, (b, fm) in enumerate(bands(z)):
            v = signed[0, fm].mean(0)[:, g]
            for vi, (xy, vis, vn) in enumerate(views):
                ax = axs[g, 2 * bi + vi]
                tri = Triangulation(xy[:, 0], xy[:, 1], c.F[vis[c.F].all(1)])
                ax.tripcolor(tri, np.zeros(len(xy)), cmap=LinearSegmentedColormap.from_list("w", ("#f7f7f5",) * 2), shading="gouraud", rasterized=True)
                ax.tricontour(tri, (lab >= 0).astype(float), levels=[0.5], colors="#bdbdb8", linewidths=0.5)
                if here[vis].any():
                    ax.tricontourf(tri, here, levels=[0.5, 1.5], colors=["#cfcfca"])
                    ax.tricontour(tri, here, levels=[0.5], colors=INK, linewidths=1.0)
                m = vis[z.vertex]
                s = ax.scatter(xy[z.vertex[m], 0], xy[z.vertex[m], 1], c=v[m], cmap=cm, vmin=-vmax, vmax=vmax,
                               s=62, edgecolors="#8a8a86", linewidths=0.4)
                ax.set_aspect("equal"); ax.axis("off")
                if g == 0:
                    ax.set_title(f"{b}, {vn}", fontsize=10)
        axs[g, 0].text(-0.02, 0.5, NICE[n].replace(" (", "\n("), transform=axs[g, 0].transAxes, ha="right", va="center", fontsize=10, color=INK)
    cb = fig.colorbar(s, ax=axs, orientation="horizontal", fraction=0.012, pad=0.015, extend="both", aspect=45)
    cb.set_label("group's signed share of the flow through the patch: + pushes with the patch's net flow, - against it", color=INK)
    _save(fig, a, "zones_maps", z.tag); plt.close(fig)


def _profile(z, v, dist, fm):
    """v (drive, freq, patch, group) -> (drive, group, distance bin) mean; nan where < 3 patches"""
    out = np.full((v.shape[0], v.shape[3], len(DB)), np.nan)
    m = v[:, fm].mean(1)
    for g in range(v.shape[3]):
        for i, (lo, hi) in enumerate(DB):
            k = (dist[g] >= lo) & (dist[g] < hi)
            if k.sum() >= 3:
                out[:, g, i] = m[:, k, g].mean(1)
    return out


def fig_profiles(a, z):
    plt = _plt()
    nm, _, dist = z.groups("path")
    size, signed = z.share("path"); ov = z.overlap("path")
    x = np.arange(len(DB)); lab = [f"{lo}-{hi}" if hi < 400 else f"{lo}+" for lo, hi in DB]
    for stem, v, yl, ylim, sc in (
            ("reach", size, "share of contributions, %", (0, 80), 100),
            ("push", signed, "signed share, %\n(+ with the net flow)", (-25, 75), 100),
            ("overlap", ov, "wave overlap with the\nother groups (-1 to +1)", (-1, 1), 1)):
        fig, ax = plt.subplots(2, len(nm), figsize=(17, 5), sharex=True, sharey=True)
        for bi, (b, fm) in enumerate(bands(z)):
            p = _profile(z, v, dist, fm) * sc
            for g, n in enumerate(nm):
                _line(ax[bi, g], x, p[:, g], label=(g == 0 and bi == 0))
                ax[bi, g].axhline(0, color=INK2, lw=0.8)
                if bi == 0: ax[bi, g].set_title(NICE[n], loc="left")
                else:
                    ax[bi, g].set_xticks(x); ax[bi, g].set_xticklabels(lab, rotation=60, fontsize=7.5)
            ax[bi, 0].set_ylabel(f"{b}\n{yl}")
        ax[0, 0].set_ylim(*ylim); ax[0, 0].legend(frameon=False, fontsize=7.5)
        fig.supxlabel("distance from the group's nearest piece to the patch, mm", fontsize=9, color=INK)
        fig.tight_layout(); _save(fig, a, stem, z.tag); plt.close(fig)


def fig_gradient(a, z):
    plt = _plt()
    nm = [str(n) for n in z.paths]; y = np.arange(len(nm))[::-1]
    U = z.upflow("path"); tot = U.sum(-1)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw=dict(width_ratios=(1.25, 1, 1)))
    _line(ax[0], z.hz, tot)
    ax[0].plot(z.hz, tot[1], color=INK2, lw=1, ls=":", label="independent inputs")
    ax[0].axhline(0, color=INK2, lw=0.8); ax[0].set_xscale("log"); ax[0].legend(frameon=False, fontsize=7.5)
    ax[0].set_xlabel("frequency (Hz)"); ax[0].set_title("All inputs: net flow along the gradient", loc="left")
    ax[0].set_ylabel("flow up the gradient / size of the flow")
    for bi, (b, fm) in enumerate(bands(z)):
        v = U[:, fm].mean(1); lo, hi = ctl_range(v); x = ax[1 + bi]
        x.hlines(y, lo, hi, color=BAND, lw=9); x.plot(v[0], y, "o", color=FIT, ms=8, mec="white")
        x.plot(v[1], y, "|", color=INK2, ms=10, mew=1.5)
        x.axvline(0, color=INK2, lw=0.8); x.set_yticks(y); x.set_yticklabels([NICE[n] for n in nm] if bi == 0 else [])
        x.set_title(f"Each group's part, {b}", loc="left"); x.set_xlabel("down  <-   flow along the gradient   ->  up")
        x.grid(axis="x", color=GRID, lw=0.6); x.set_axisbelow(True)
    r = max(abs(np.r_[ax[1].get_xlim(), ax[2].get_xlim()])); [x.set_xlim(-r, r) for x in ax[1:]]
    ax[2].text(0.98, 0.02, "dot: fitted   bar: six controls\ntick: independent", transform=ax[2].transAxes, ha="right", fontsize=7.5, color=INK2)
    fig.tight_layout(); _save(fig, a, "gradient", z.tag); plt.close(fig)
    # by position
    V = np.stack([z.upflow("path", z.fifth == q) for q in range(5)], -1)      # d, f, g, fifth
    V = np.concatenate([V, V.sum(2, keepdims=True)], 2)
    fig, ax = plt.subplots(2, 9, figsize=(18, 4.8), sharex=True, sharey=True)
    for bi, (b, fm) in enumerate(bands(z)):
        for g in range(9):
            _line(ax[bi, g], np.arange(5), V[:, fm].mean(1)[:, g], label=(g == 0 and bi == 0))
            ax[bi, g].axhline(0, color=INK2, lw=0.8)
            if bi == 0: ax[bi, g].set_title(NICE[nm[g]] if g < 8 else "all groups together", loc="left")
            ax[bi, g].set_xticks(range(5)); ax[bi, g].set_xticklabels(["sensory", "", "", "", "trans-\nmodal"], fontsize=7.5)
        ax[bi, 0].set_ylabel(f"{b}\nflow up the gradient /\nsize of the flow")
    ax[0, 0].legend(frameon=False, fontsize=7.5)
    fig.supxlabel("position of the patch on the principal gradient (fifths)", fontsize=9, color=INK)
    fig.tight_layout(); _save(fig, a, "gradient_position", z.tag); plt.close(fig)


def cmd_figs(a):
    z = Zones(a.tag)
    fig_distance(a, z); fig_maps(a, z); fig_profiles(a, z); fig_gradient(a, z)


NAMES = dict(nobp_sm6_s3_box="reference", nobp_sm6_s3_seed1_box="other start", nobp_sm6_s3_grad_box="other solver")


def observations(z):
    """The main observations on the reference solve, each as a test any solution can pass or
    fail. Fixed on the reference before the other solutions were split. -> list of (id,
    statement, holds, the numbers)."""
    out = []
    nm, _, zn = zone_numbers(z, "path"); ix = {n: i for i, n in enumerate(nm)}
    V, S1, S2, RS, AM = (ix[k] for k in ("LGN_V1", "VPL_S1", "VPI_S2", "AVAM_retrospl", "amygdala"))
    short = [NICE[n] for n in nm]
    def rng(k): return ctl_range(zn[k])
    def show(k, gs, f="{:+.2f}"):
        lo, hi = rng(k)
        return ", ".join(f"{short[g]} {f.format(zn[k][0, g])} ({f.format(lo[g])}..{f.format(hi[g])})" for g in gs)
    above = lambda k, g: zn[k][0, g] > rng(k)[1][g]
    below = lambda k, g: zn[k][0, g] < rng(k)[0][g]
    add = lambda i, t, ok, n: out.append((i, t, bool(ok), n))
    d = distance_numbers(z); lo, hi = ctl_range(d["opposing"]); o = d["opposing"][0]
    a, b = (o < lo)[z.slow].sum(), (o > hi)[z.fast].sum()
    add("D1", "Slow: less of the contribution opposes the net flow than under every control (most slow bins)", a >= 4, f"{a} of {z.slow.sum()} bins")
    add("D2", "Fast: more of it opposes the net flow than under every control (most fast bins)", b >= 4, f"{b} of {z.fast.sum()} bins")
    lo, hi = ctl_range(d["mean"]); m = d["mean"][0]; ex = np.maximum(lo - m, m - hi).max()
    add("D3", "Contributing pieces are about as far away as under the controls (within 5 mm of their range in every bin)", ex <= 5, f"{m.min():.0f}-{m.max():.0f} mm; furthest outside the range {max(ex, 0):.0f} mm")
    df = d["against"][0] - d["withflow"][0]
    add("D4", "Pieces pushing against the net flow are further away than those pushing with it, in every bin", (df > 0).all(), f"by {df.min():.0f} to {df.max():.0f} mm (controls, mean {np.mean((d['against'] - d['withflow'])[2:]):.0f} mm)")
    s = zn["size_slow"][0]
    add("Z1", "Slow: visual and somatosensory are the two largest groups, each larger than under every control", set(np.argsort(-s)[:2]) == {V, S1} and above("size_slow", V) and above("size_slow", S1), show("size_slow", (V, S1), "{:.2f}"))
    add("Z2", "Amygdalocortical is smaller than under every control, slow and fast", below("size_slow", AM) and below("size_fast", AM), "slow " + show("size_slow", (AM,), "{:.2f}") + "; fast " + show("size_fast", (AM,), "{:.2f}"))
    g4 = (V, S1, S2, RS)
    add("Z3", "Slow: the waves of visual, somatosensory, S2/insula and retrosplenial arrive in step with the rest, near and far, more than under every control", all(above(f"overlap_{q}_slow", g) and zn[f"overlap_{q}_slow"][0, g] > 0 for g in g4 for q in ("near", "far")), "far " + show("overlap_far_slow", g4))
    add("Z4", "Slow, near: amygdalocortical waves oppose the rest, more than under every control", below("overlap_near_slow", AM) and zn["overlap_near_slow"][0, AM] < 0, show("overlap_near_slow", (AM,)))
    g7 = [g for g in range(8) if nm[g] != "olfactory"]
    n = sum(below(f"overlap_{q}_fast", g) and zn[f"overlap_{q}_fast"][0, g] < 0 for g in g7 for q in ("near", "far"))
    add("Z5", "Fast: the waves of every group but olfactory oppose the rest, near and far, more than under every control", n == 14, f"{n} of 14 group-by-distance cells; near " + show("overlap_near_fast", g7))
    add("Z6", "Slow: visual and somatosensory push with the net flow at patches over 80 mm away, more than under every control", all(above("push_far_slow", g) and zn["push_far_slow"][0, g] > 0 for g in (V, S1)), show("push_far_slow", (V, S1)))
    w = np.median(z.within("path")[:, z.slow], (1, 2)); t = [DRIVES.index(f"timing{s}") for s in range(3)]
    add("Z7", "Slow: amygdalocortical pieces cancel among themselves (power below that of incoherent pieces)", w[0, AM] < 1 and w[0, AM] < w[t, AM].min(), f"{w[0, AM]:.2f} of the incoherent power ({w[t, AM].min():.2f}..{w[t, AM].max():.2f})")
    U = z.upflow("path"); T = U.sum(-1); u = {b: U[:, fm].mean(1) for b, fm in bands(z)}
    def U_(b, g):
        lo, hi = ctl_range(u[b]); return f"{short[g]} {u[b][0, g]:+.3f} ({lo[g]:+.3f}..{hi[g]:+.3f})"
    up = lambda b, g: u[b][0, g] > ctl_range(u[b])[1][g]
    dn = lambda b, g: u[b][0, g] < ctl_range(u[b])[0][g]
    for i, b, fm in (("G1", "slow", z.slow), ("G2", "fast", z.fast)):
        v = T[:, fm].mean(1); lo, hi = ctl_range(v); nb = (T[0] > ctl_range(T)[1])[fm].sum()
        add(i, f"{b.capitalize()}: the flow runs up the gradient, more than under every control", v[0] > hi and v[0] > 0, f"{v[0]:+.2f} ({lo:+.2f}..{hi:+.2f}), independent {v[1]:+.2f}; above every control in {nb} of {fm.sum()} bins")
    add("G3", "Somatosensory is the largest up-gradient contributor and visual the second, slow and fast", all(list(np.argsort(-u[b][0])[:2]) == [S1, V] for b in u), "; ".join(f"{b}: " + ", ".join(f"{short[g]} {u[b][0, g]:+.3f}" for g in np.argsort(-u[b][0])[:3]) for b in u))
    add("G4", "Slow: visual, somatosensory and S2/insula each push more up the gradient than under every control", all(up("slow", g) for g in (V, S1, S2)), ", ".join(U_("slow", g) for g in (V, S1, S2)))
    add("G5", "Slow: amygdalocortical pushes down the gradient under the controls, and less than half as hard under the fit", u["slow"][0, AM] > 0.5 * ctl_range(u["slow"])[1][AM] and ctl_range(u["slow"])[1][AM] < 0, U_("slow", AM))
    add("G6", "Retrosplenial pushes up the gradient when slow and down when fast, each beyond every control", up("slow", RS) and dn("fast", RS) and u["slow"][0, RS] > 0 > u["fast"][0, RS], "slow " + U_("slow", RS) + "; fast " + U_("fast", RS))
    F = [z.upflow("path", z.fifth == q).sum(-1)[:, z.slow].mean(1) for q in range(5)]
    ok = all(F[q][0] > ctl_range(F[q])[1] for q in (2, 3))
    add("G7", "Slow: the excess over the controls is in the middle of the gradient (third and fourth fifths)", ok, ", ".join(f"fifth {q + 1} {F[q][0]:+.2f} ({ctl_range(F[q])[0]:+.2f}..{ctl_range(F[q])[1]:+.2f})" for q in range(5)))
    return out


def cmd_compare(a):
    import csv
    tags = a.tags.split(","); Z = [Zones(t) for t in tags]; lab = [NAMES.get(t, t) for t in tags]
    L = []; say = lambda s="": (L.append(s), print(s))
    obs = [observations(z) for z in Z]
    say("The main observations on " + lab[0] + ", tested the same way on each solution. In brackets: range over "
        "the solution's own six controls.")
    for i in range(len(obs[0])):
        h = [o[i][2] for o in obs]
        say(f"\n{obs[0][i][0]}  {obs[0][i][1]}\n    holds on {sum(h)} of {len(h)}")
        for l, o in zip(lab, obs):
            say(f"    {l:13s} {'yes' if o[i][2] else 'NO ':3s}  {o[i][3]}")
    say("\nAgreement of the group summaries and maps with " + lab[0] + " (Pearson r)")
    s0 = Z[0].share("path")[1]
    for l, z in list(zip(lab, Z))[1:]:
        for lev, t in (("path", "8 pathways"), ("parc", "27 parcels")):
            A, B = Z[0].share(lev)[0], z.share(lev)[0]; Ua, Ub = Z[0].upflow(lev), z.upflow(lev)
            say(f"  {l}, {t}: " + "; ".join(
                f"{b}: size {np.corrcoef(A[0, fm].mean((0, 1)), B[0, fm].mean((0, 1)))[0, 1]:+.2f}, up-gradient "
                f"{np.corrcoef(Ua[0, fm].mean(0), Ub[0, fm].mean(0))[0, 1]:+.2f}" for b, fm in bands(z)))
        s1 = z.share("path")[1]
        for b, fm in bands(z):
            say(f"  {l}, map of signed share over the 150 patches, {b}: " + ", ".join(
                f"{NICE[str(n)]} {np.corrcoef(s0[0, fm].mean(0)[:, g], s1[0, fm].mean(0)[:, g])[0, 1]:+.2f}" for g, n in enumerate(z.paths))
                + " | against a timing control of its own solve, mean of 3: " + ", ".join(
                f"{np.mean([np.corrcoef(s0[0, fm].mean(0)[:, g], s0[DRIVES.index(f'timing{s}'), fm].mean(0)[:, g])[0, 1] for s in range(3)]):+.2f}" for g in range(8)))
    # parcel table, all solutions
    p = os.path.join(a.out, "parcels_all_solutions.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        cols = [f"{k}_{b}" for k in ("size", "overlap", "up") for b in ("slow", "fast")]
        w.writerow(["parcel", "pathway", "pieces"] + [f"{c}_{l.replace(' ', '_')}{s}" for c in cols for l in lab for s in ("", "_vs_ctl")])
        P = []
        for z in Z:
            v = {}
            for b, fm in bands(z):
                v[f"size_{b}"] = z.share("parc")[0][:, fm].mean((1, 2)); v[f"overlap_{b}"] = z.overlap("parc")[:, fm].mean((1, 2))
                v[f"up_{b}"] = z.upflow("parc")[:, fm].mean(1)
            P.append(v)
        for g, n in enumerate(Z[0].parcels):
            k = int(np.flatnonzero(Z[0].Gq[g])[0])
            r = [n, NICE[str(Z[0].paths[Z[0].Gp[:, k].argmax()])], int(Z[0].Gq[g].sum())]
            for c in cols:
                for v in P:
                    lo, hi = ctl_range(v[c]); x = v[c][0, g]
                    r += [f"{x:.3f}", "above" if x > hi[g] else "below" if x < lo[g] else "within"]
            w.writerow(r)
    with open(os.path.join(a.out, "compare.txt"), "w") as f:
        f.write("\n".join(L) + "\n")
    # figure: size, overlap, up-gradient per group, three solutions
    plt = _plt(); y = np.arange(8)[::-1]
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.2), sharey=True, sharex="col")
    for bi, b in enumerate(("slow", "fast")):
        for ci, (t, fn, sc) in enumerate((
                ("Size: share of contributions, %", lambda z, fm: z.share("path")[0][:, fm].mean((1, 2)), 100),
                ("Wave overlap with the other groups", lambda z, fm: z.overlap("path")[:, fm].mean((1, 2)), 1),
                ("Flow up (+) or down (-) the gradient", lambda z, fm: z.upflow("path")[:, fm].mean(1), 1))):
            x = ax[bi, ci]
            for i, (z, l, col) in enumerate(zip(Z, lab, (FIT, C2, C3))):
                v = fn(z, dict(bands(z))[b]) * sc; lo, hi = ctl_range(v); yy = y + 0.24 * (1 - i)
                x.hlines(yy, lo, hi, color=BAND, lw=5)
                x.plot(v[0], yy, "osD"[i], color=col, ms=6.5, mec="white", mew=0.7, label=l)
            x.axvline(0, color=INK2, lw=0.8); x.grid(axis="x", color=GRID, lw=0.6); x.set_axisbelow(True)
            x.set_yticks(y); x.set_yticklabels([NICE[str(n)] for n in Z[0].paths])
            if bi == 0: x.set_title(t, loc="left")
            for h in y[:-1]: x.axhline(h - 0.5, color=GRID, lw=0.5)
        ax[bi, 0].set_ylabel(b, fontsize=11)
    h_, l_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h_, [f"{l}" for l in l_], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, -0.01, "grey bars: range of each solution's own six controls", ha="center", fontsize=8, color=INK2)
    fig.tight_layout(); _save(fig, a, "three_solutions", "groups"); plt.close(fig)
