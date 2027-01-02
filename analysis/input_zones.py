"""Which inputs shape the energy flow where: zones of influence of the input groups, and
what each group contributes to flow up and down the principal gradient.

The medium is linear, so at one frequency the time-averaged energy flow through a patch is
an exact sum over inputs (each one's own part) and over pairs of inputs (their
interference); see analysis/interplay.py, whose patches, flow matrices and controls are
used unchanged. Here the inputs are grouped by anatomy, the 8 ascending pathways and the 27
Glasser parcels, and every group is credited with

    c_g = its own part (every term inside the group) + half of every pair term it shares
          with an input outside the group,

so the credits sum exactly to the patch's flow. This is taken in two directions: along the
patch's own net flow (does the group push with the flow or against it?), and up the
principal gradient. The same split is made of wave power (depth squared), which gives

    overlap_g = 2 Re<h_g, h_rest> / (2 |h_g| |h_rest|),  between -1 and +1,

how far the group's waves arrive in step (+1) or opposed (-1) with everyone else's.

  python analysis/input_zones.py split   --tag TAG    # transfer fields and all splits
  python analysis/input_zones.py report  --tag TAG    # tables (.txt, .csv) to --out
  python analysis/input_zones.py figs    --tag TAG    # figures to --figs
  python analysis/input_zones.py compare --tags A,B,C # observations across solutions

`split` runs the fitted drive and its controls (independent, random x3, timing x3).
Slow is below 0.4 cycles per decay time, fast above 0.7, as in logs/survive."""
import _path  # noqa: F401
import os, argparse, csv
import numpy as np

from paths import RESULTS
import waves
from interplay import geometry, cortex_patches, steering_matrices, control_drive

ROOT = os.path.dirname(RESULTS)
DRIVES = ["fitted", "independent"] + [f"{k}{s}" for k in ("random", "timing") for s in range(3)]
CTL = DRIVES[2:]                                   # the six coherent controls
NEAR, FAR = 40.0, 80.0                             # mm, patch centre to the group's edge
SLOW, FAST = 0.4, 0.7                              # cycles per decay time
PATH = ["LGN_V1", "MGv_A1", "VPL_S1", "VPI_S2", "VPMpc_taste", "olfactory",
        "AVAM_retrospl", "amygdala"]
NICE = dict(LGN_V1="visual (V1)", MGv_A1="auditory (A1)", VPL_S1="somatosensory (S1)",
            VPI_S2="S2 / insula", VPMpc_taste="taste", olfactory="olfactory",
            AVAM_retrospl="retrosplenial", amygdala="amygdalocortical")


def piece_parcels(c, labels, K):
    names = [str(v).removeprefix("L_").removesuffix("_ROI") for v in c.names]
    lab, L = np.asarray(c.lab), np.asarray(labels)
    out, pur = [], []
    for k in range(K):
        n = np.bincount(lab[L == k])
        out.append(names[int(n.argmax())]); pur.append(n.max() / n.sum())
    return out, np.array(pur)


def block_sums(C, G):
    """Within-group sums of C (K,K) for group membership G (g, K)."""
    return np.einsum("gk,kl,gl->g", G, C, G, optimize=True)


def cmd_split(a):
    from mesh_cache import load_cortex
    c = load_cortex("fsaverage5", verbose=False)
    split_run(c, waves.Surface(c), waves.load_run(c, a.tag), a.tag, a.tau)


def split_run(c, S, run, tag, tau):
    """All the splits of one input (run["S"]) and its controls -> results/input_zones_<tag>.npz"""
    K = len(run["tags"])
    D, _, _ = geometry(c, S, run["labels"], K)
    g1 = np.load(os.path.join(ROOT, "data", "cache", f"cortical_maps_{c.mesh}.npz"))["grad1"]
    patches = cortex_patches(c, S, 15.0, 10.0, g1)
    parc, purity = piece_parcels(c, run["labels"], K)
    path = waves.pathway_groups(c, run["labels"], K)
    assert "?" not in path
    from ascending_basis import FIRST_GROUPS
    plist = [p for g in PATH for p in FIRST_GROUPS[g]]
    missing = [p for p in plist if p not in parc]
    print(f"  {tag}: {K} pieces; parcels that are no piece's majority: {missing or 'none'}; "
          f"piece purity min {purity.min():.2f}, median {np.median(purity):.2f}")
    plist = [p for p in plist if p in parc]
    Gp = np.array([[x == g for x in path] for g in PATH], float)
    Gq = np.array([[x == g for x in parc] for g in plist], float)
    hzb = run["idx"] / run["ref_frames"] / run["frame_s"]
    grid = np.unique([int(np.argmin(np.abs(np.log(hzb / f)))) for f in np.geomspace(0.005, 0.5, 14)])
    hz = hzb[grid]
    H, U, depth = waves.transfer_fields(c, run, hz, velocity=True)
    area, nrm = np.asarray(c.A), np.asarray(c.m.vertex_normal)
    Ss = {}
    for d in DRIVES:
        kind, seed = (d, 0) if d in ("fitted", "independent") else (d[:-1], int(d[-1]))
        X = control_drive(run, kind, seed)["S"][grid]
        Ss[d] = 0.5 * (X + X.conj().transpose(0, 2, 1))
    nd, nf, npch = len(DRIVES), len(hz), len(patches)
    A = lambda *s: np.zeros((nd, nf, npch) + s, np.float32)
    o = dict(F=A(2), pw=A(), c_net=A(K), c_up=A(K), own_net=A(K), own_up=A(K))
    for nm, n in (("path", len(PATH)), ("parc", len(plist))):
        for q in ("net", "up", "pow"):
            o[f"{nm}_own_{q}"] = A(n)
        o[f"{nm}_c_pow"] = A(n)
    worst = 0.0
    for fi in range(nf):
        for p, P in enumerate(patches):
            M = steering_matrices(P, H[fi], U[fi], depth, area, nrm, S.V)
            for d, dn in enumerate(DRIVES):
                St = Ss[dn][fi].T
                Ca, Cc, Cg = (np.real(M[k] * St) for k in ("along", "across", "G"))
                Fa, Fc = Ca.sum(), Cc.sum()
                n = np.array([Fa, Fc]) / max(np.hypot(Fa, Fc), 1e-30)
                Cn = n[0] * Ca + n[1] * Cc
                ix = (d, fi, p)
                o["F"][ix] = Fa, Fc
                o["pw"][ix] = Cg.sum()
                cn, cu, cg = (0.5 * (X.sum(0) + X.sum(1)) for X in (Cn, Ca, Cg))
                o["c_net"][ix], o["c_up"][ix] = cn, cu
                o["own_net"][ix], o["own_up"][ix] = np.diag(Cn), np.diag(Ca)
                for nm, G in (("path", Gp), ("parc", Gq)):
                    o[f"{nm}_own_net"][ix] = block_sums(Cn, G)
                    o[f"{nm}_own_up"][ix] = block_sums(Ca, G)
                    o[f"{nm}_own_pow"][ix] = block_sums(Cg, G)
                    o[f"{nm}_c_pow"][ix] = G @ cg
                worst = max(worst, abs((Gp @ cu).sum() - Fa) / max(np.abs(cu).sum(), 1e-30))
        print(f"    {hz[fi]:.4f} Hz done", flush=True)
    print(f"  groups' credits against the total: worst error {worst:.1e} of the summed parts")
    lab = np.asarray(run["labels"])
    names = [str(v).removeprefix("L_").removesuffix("_ROI") for v in c.names]
    vx = np.array([P["vertex"] for P in patches])
    f = os.path.join(RESULTS, f"input_zones_{tag}.npz")
    np.savez_compressed(
        f, drives=np.array(DRIVES), hz=hz, tau=float(tau), parcels=np.array(plist),
        paths=np.array(PATH), Gp=Gp, Gq=Gq, vertex=vx, D=D[:, vx].astype(np.float32),
        grad=np.array([g1[P["pv"]].mean() for P in patches]),
        name=np.array([names[int(c.lab[v])] for v in vx]),
        piece_area=np.array([area[lab == k].sum() for k in range(K)]),
        power_in=np.stack([np.real(np.einsum("fkk->fk", Ss[d])) for d in DRIVES]), **o)
    print(f"  wrote {f}")
    # the rebuilt solve against the per-patch splits kept in git
    ref = os.path.join(RESULTS, f"interplay_combine_all_{tag}.npz")
    if os.path.exists(ref):
        rows = np.load(ref, allow_pickle=True)["rows"]
        up0 = np.array([[r["up"] for r in rr] for rr in rows])
        pw0 = np.array([[r["power"] for r in rr] for rr in rows])
        up1 = o["F"][0, ..., 0] / np.hypot(o["F"][0, ..., 0], o["F"][0, ..., 1])
        print(f"  against the kept splits: up-gradient cosine r {np.corrcoef(up0.ravel(), up1.ravel())[0, 1]:.6f}, "
              f"power r {np.corrcoef(np.log(pw0.ravel()), np.log(o['pw'][0].ravel()))[0, 1]:.6f}")


# ============================================================ derived quantities

class Zones:
    def __init__(self, tag):
        z = np.load(os.path.join(RESULTS, f"input_zones_{tag}.npz"), allow_pickle=True)
        self.tag = tag
        for k in z.files:
            setattr(self, k, z[k])
        self.x = self.hz * float(self.tau)
        self.slow, self.fast = self.x < SLOW, self.x > FAST
        self.mag = np.hypot(self.F[..., 0], self.F[..., 1])
        q = np.percentile(self.grad, [20, 40, 60, 80])
        self.fifth = np.digitize(self.grad, q)

    def groups(self, level):
        """-> names, membership, distance (g, patch) from the group's nearest piece"""
        nm, G = (self.paths, self.Gp) if level == "path" else (self.parcels, self.Gq)
        dist = np.array([self.D[g > 0].min(0) for g in G])
        return [str(n) for n in nm], G, dist

    def credit(self, level, which):
        """(drive, freq, patch, group) credit along the net flow or up the gradient."""
        G = self.Gp if level == "path" else self.Gq
        return np.einsum("dfpk,gk->dfpg", getattr(self, f"c_{which}"), G)

    def share(self, level):
        """size and signed share of each group's credit along the net flow, per patch"""
        c = self.credit(level, "net")
        t = np.abs(c).sum(-1, keepdims=True)
        return np.abs(c) / t, c / t

    def overlap(self, level):
        own, cp = getattr(self, f"{level}_own_pow"), getattr(self, f"{level}_c_pow")
        X = 2 * (cp - own)                                         # full cross term
        rest = np.maximum(self.pw[..., None] - own - X, 0)
        return X / np.maximum(2 * np.sqrt(own * rest), 1e-30)

    def within(self, level):
        """a group's wave power at a patch when driven alone, over what its pieces would
        give with no coherence between them: above 1 its own pieces add up, below 1 they
        cancel each other. Drives that keep the fitted loudness only (not random)."""
        own = getattr(self, f"{level}_own_pow")
        return own / own[DRIVES.index("independent")][None]

    def upflow(self, level, mask=None):
        """(drive, freq, group): the group's flow up the gradient summed over the patches,
        over the summed size of the net flow there. Groups add to the flow-weighted mean
        cosine between the flow and the gradient."""
        m = np.ones(len(self.grad), bool) if mask is None else mask
        return (self.credit(level, "up")[:, :, m].sum(2)
                / self.mag[:, :, m].sum(2)[..., None])

    def upflow_equal(self, level):
        """the same with every patch counting equally: the group's credit up the gradient
        over the summed sizes of all groups' credits up the gradient there"""
        c = self.credit(level, "up")
        return (c / np.abs(c).sum(-1, keepdims=True)).mean(2)


def switch(tag, tau):
    """where reinforcing and cancelling patches are equally common, Hz (nan if not run)"""
    f = os.path.join(RESULTS, f"interplay_combine_all_{tag}.npz")
    if not os.path.exists(f):
        return np.nan
    from phase_reach import _last_cross
    z = np.load(f, allow_pickle=True)
    c = np.array([[r["cat"] for r in rr] for rr in z["rows"]])
    return _last_cross(z["hz"] * tau, (c == "reinforcing").mean(1) - (c == "cancelling").mean(1)) / tau


def bands(z):
    return (("slow", z.slow), ("fast", z.fast))


def ctl_range(v):
    """v (drive, ...) -> min, max over the six controls"""
    i = [DRIVES.index(d) for d in CTL]
    return v[i].min(0), v[i].max(0)


def dist_bins(dist):
    return dict(near=dist < NEAR, mid=(dist >= NEAR) & (dist <= FAR), far=dist > FAR)


def zone_numbers(z, level):
    """name -> array (drive, group) for each table column."""
    nm, G, dist = z.groups(level)
    size, signed = z.share(level)
    ov = z.overlap(level)
    db = dist_bins(dist)
    out = {}
    for b, fm in bands(z):
        s = size[:, fm].mean(1)                                    # (d, p, g)
        w = s / s.sum(1, keepdims=True)
        out[f"size_{b}"] = s.mean(1)
        out[f"dist_{b}"] = np.einsum("dpg,gp->dg", w, dist)
        for q in ("near", "far"):
            m = db[q].T[None].astype(float)                        # (1, p, g)
            n = np.maximum(m.sum(1), 1e-9)
            avg = lambda v: np.where(m.sum(1) > 0, (v[:, fm].mean(1) * m).sum(1) / n, np.nan)
            out[f"size_{q}_{b}"] = avg(size)
            out[f"push_{q}_{b}"] = avg(signed)
            out[f"overlap_{q}_{b}"] = avg(ov)
    return nm, dist, out


def distance_numbers(z):
    """Per drive and frequency: how far each patch's contributing pieces are."""
    a = np.abs(z.c_net); w = a / a.sum(-1, keepdims=True)
    D = z.D.T                                                      # (patch, piece)
    pos, neg = np.maximum(z.c_net, 0), np.maximum(-z.c_net, 0)
    md = lambda v: (v * D).sum(-1) / np.maximum(v.sum(-1), 1e-30)
    own = np.abs(z.own_net)
    return dict(mean=np.median(md(w), -1), withflow=np.median(md(pos), -1),
                against=np.median(md(neg), -1), own=np.median(md(own), -1),
                opposing=np.median(neg.sum(-1) / a.sum(-1), -1),
                near=(w * (D < NEAR)).sum(-1).mean(-1),
                mid=(w * ((D >= NEAR) & (D <= FAR))).sum(-1).mean(-1),
                far=(w * (D > FAR)).sum(-1).mean(-1), patch=md(w))


# ============================================================ tables

def cmd_report(a):
    z = Zones(a.tag)
    os.makedirs(a.out, exist_ok=True)
    L = []
    say = lambda s="": (L.append(s), print(s))
    D = z.D.T
    say(f"{a.tag}: {D.shape[0]} patches, {D.shape[1]} input pieces, {len(z.hz)} frequencies")
    say(f"slow: {z.hz[z.slow].min():.4f}-{z.hz[z.slow].max():.4f} Hz ({z.slow.sum()} bins); "
        f"fast: {z.hz[z.fast].min():.4f}-{z.hz[z.fast].max():.4f} Hz ({z.fast.sum()} bins)")
    say("controls in brackets: range over 3 random and 3 timing-only inputs")

    # ---- distance
    dn = distance_numbers(z)
    say("\n1. How far away each patch's contributing pieces are (mm along the surface, patch centre"
        " to piece edge; medians over patches, weighted by size of contribution)")
    say(f"   all pieces weighted equally: median patch {np.median(D.mean(1)):.0f} mm; share of pieces "
        f"< {NEAR:.0f} mm {np.mean(D < NEAR):.0%}, > {FAR:.0f} mm {np.mean(D > FAR):.0%}")
    say("   Hz      cyc/dec  mean distance        pushing with / against flow   opposing share    "
        "share < 40 mm      share > 80 mm      independent: mean")
    lo, hi = {}, {}
    for k in dn:
        lo[k], hi[k] = ctl_range(dn[k])
    rowsD = []
    for i, h in enumerate(z.hz):
        g = lambda k, f="{:.0f}": f"{f.format(dn[k][0, i])} ({f.format(lo[k][i])}-{f.format(hi[k][i])})"
        say(f"   {h:.4f}  {z.x[i]:5.2f}    {g('mean'):18s}   {dn['withflow'][0, i]:.0f} / {dn['against'][0, i]:.0f}"
            f"                       {g('opposing', '{:.0%}'):16s}  {g('near', '{:.0%}'):17s}  "
            f"{g('far', '{:.0%}'):17s}  {dn['mean'][1, i]:.0f}")
        rowsD.append([h, z.x[i]] + [v for k in ("mean", "withflow", "against", "opposing", "near", "far")
                                    for v in (dn[k][0, i], lo[k][i], hi[k][i])] + [dn["mean"][1, i]])
    cf = os.path.join(RESULTS, f"interplay_combine_all_{a.tag}.npz")
    if os.path.exists(cf):
        cats = np.array([[r["cat"] for r in rr] for rr in np.load(cf, allow_pickle=True)["rows"]])
        say("   mean distance by how the patch's flow is made (patch-frequency pairs, fitted input)")
        for b, fm in bands(z):
            say(f"     {b}: " + ", ".join(
                f"{k} {np.median(dn['patch'][0][fm][cats[fm] == k]):.0f} mm (n={int((cats[fm] == k).sum())})"
                for k in ("single source", "reinforcing", "cancelling", "other") if (cats[fm] == k).any()))
    with open(os.path.join(a.out, f"distance_{a.tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hz", "cycles_per_decay"] + [f"{k}_{s}" for k in
                   ("mean_mm", "with_mm", "against_mm", "opposing_share", "share_lt40mm", "share_gt80mm")
                   for s in ("fitted", "ctl_min", "ctl_max")] + ["independent_mean_mm"])
        w.writerows([[f"{v:.4g}" for v in r] for r in rowsD])

    # ---- zones
    pin = z.power_in
    for level, title in (("path", "pathway groups"), ("parc", "parcels")):
        nm, dist, zn = zone_numbers(z, level)
        G = z.groups(level)[1]
        say(f"\n2. Zones of influence, {title}. size: the group's share of all contributions at a "
            f"patch, mean over patches. dist: size-weighted mean distance (mm), with the plain mean over "
            f"patches. push: signed share, + with the patch's net flow, - against. overlap: -1 opposed "
            f"to +1 in step with the other groups' waves. near < {NEAR:.0f} mm, far > {FAR:.0f} mm")
        cols = [f"{k}_{b}" for b in ("slow", "fast") for k in
                ("size", "dist", "size_near", "size_far", "push_near", "push_far", "overlap_near", "overlap_far")]
        hdr = ["group", "pieces", "area_mm2", "power_slow", "power_fast", "n_near", "n_far", "dist_plain"]
        rows = []
        pfrac = np.stack([(pin @ g) / pin.sum(-1) for g in G], -1)      # (d, f, g)
        for g, n in enumerate(nm):
            r = [n, int(G[g].sum()), z.piece_area[G[g] > 0].sum(), pfrac[0][z.slow, g].mean(),
                 pfrac[0][z.fast, g].mean(), int((dist[g] < NEAR).sum()), int((dist[g] > FAR).sum()),
                 dist[g].mean()]
            for k in cols:
                l_, h_ = ctl_range(zn[k]); r += [zn[k][0, g], l_[g], h_[g]]
            rows.append(r)
        with open(os.path.join(a.out, f"zones_{level}_{a.tag}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr + [f"{k}_{s}" for k in cols for s in ("fitted", "ctl_min", "ctl_max")])
            w.writerows([[v if isinstance(v, (str, int)) else f"{v:.4g}" for v in r] for r in rows])
        for r in rows:
            say(f"   {r[0]:14s} {r[1]:3d} pieces {r[2]:5.0f} mm2, input power {r[3]:.0%} slow {r[4]:.0%} fast; "
                f"{r[5]} near and {r[6]} far patches, plain distance {r[7]:.0f} mm")
            for bi, b in enumerate(("slow", "fast")):
                v = [r[8 + 3 * (bi * 8 + j): 11 + 3 * (bi * 8 + j)] for j in range(8)]
                pc = lambda t: f"{t[0]:.0%} ({t[1]:.0%}..{t[2]:.0%})"
                fl = lambda t: f"{t[0]:+.2f} ({t[1]:+.2f}..{t[2]:+.2f})"
                say(f"     {b}: size {pc(v[0])}, dist {v[1][0]:.0f} ({v[1][1]:.0f}-{v[1][2]:.0f}); near size "
                    f"{pc(v[2])}, far {pc(v[3])}; push near {fl(v[4])}, far {fl(v[5])}; overlap near "
                    f"{fl(v[6])}, far {fl(v[7])}")

    say("\n   Within each pathway group: its wave power when driven alone, over what its pieces would give "
        "without coherence (median patch and bin; >1 its pieces add up, <1 they cancel). In brackets the 3 "
        "timing-only controls")
    wi = z.within("path"); ti = [DRIVES.index(f"timing{s}") for s in range(3)]
    for b, fm in bands(z):
        v = np.median(wi[:, fm], (1, 2))
        say(f"     {b}: " + "; ".join(f"{n} {v[0, g]:.2f} ({v[ti, g].min():.2f}-{v[ti, g].max():.2f})"
                                       for g, n in enumerate(z.paths)))

    # ---- gradient
    say("\n3. Flow up the principal gradient. Per frequency: the flow's component up the gradient summed "
        "over patches, over the summed size of the flow (total = flow-weighted mean cosine); each group's "
        "credit adds to the total")
    nm = [str(n) for n in z.paths]
    Uu = z.upflow("path"); tot = Uu.sum(-1); l_, h_ = ctl_range(tot)
    say("   Hz      total: fitted (controls) independent | " + "  ".join(f"{n[:9]:>9s}" for n in nm))
    for i, h in enumerate(z.hz):
        say(f"   {h:.4f}  {tot[0, i]:+.2f} ({l_[i]:+.2f}..{h_[i]:+.2f}) {tot[1, i]:+.2f}          | "
            + "  ".join(f"{v:+9.3f}" for v in Uu[0, i]))
    grows = []
    regions = [("all", None)] + [(f"fifth{q + 1}", z.fifth == q) for q in range(5)]
    for level in ("path", "parc"):
        nml = z.groups(level)[0]
        for rn, m in regions:
            U = z.upflow(level, m)
            for b, fm in bands(z):
                v = U[:, fm].mean(1); l_, h_ = ctl_range(v)
                tv = v.sum(-1); tl, th = ctl_range(tv)
                for g, n in enumerate(nml):
                    grows.append([level, n, rn, b, v[0, g], l_[g], h_[g], v[1, g]])
                grows.append([level, "TOTAL", rn, b, tv[0], tl, th, tv[1]])
    with open(os.path.join(a.out, f"gradient_{a.tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "group", "patches", "band", "fitted", "ctl_min", "ctl_max", "independent"])
        w.writerows([r[:4] + [f"{v:.4g}" for v in r[4:]] for r in grows])
    for rn, _ in regions:
        for b, _ in bands(z):
            say(f"   {rn}, {b}: " + "; ".join(
                f"{r[1]} {r[4]:+.3f} ({r[5]:+.3f}..{r[6]:+.3f}) ind {r[7]:+.3f}"
                for r in grows if r[0] == "path" and r[2] == rn and r[3] == b))
    E = z.upflow_equal("path")
    say("   every patch counted equally (credit over the summed size of the groups' credits):")
    for b, fm in bands(z):
        v = E[:, fm].mean(1); l_, h_ = ctl_range(v)
        say(f"     {b}: " + "; ".join(f"{n} {v[0, g]:+.3f} ({l_[g]:+.3f}..{h_[g]:+.3f})"
                                       for g, n in enumerate(nm))
            + f"; total {v[0].sum():+.3f}")
    with open(os.path.join(a.out, f"report_{a.tag}.txt"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("split", "report", "figs", "compare"))
    ap.add_argument("--tag", default="nobp_sm6_s3_box")
    ap.add_argument("--tags", default="nobp_sm6_s3_box,nobp_sm6_s3_seed1_box,nobp_sm6_s3_grad_box")
    ap.add_argument("--tau", type=float, default=8.3333, help="the medium's decay time, s")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/framing/sessions/logs/5"))
    ap.add_argument("--figs", default=os.path.join(ROOT, "docs/figures/sessions/5"))
    a = ap.parse_args()
    if a.cmd in ("figs", "compare"):
        import input_zones_figs as Z
        dict(figs=Z.cmd_figs, compare=Z.cmd_compare)[a.cmd](a)
    else:
        dict(split=cmd_split, report=cmd_report)[a.cmd](a)
