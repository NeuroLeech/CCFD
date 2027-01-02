"""`input_starts.py check`: every finding of 5_results.md on the fitted input, set against the
same number on the solver's unfitted random starts. Outside = outside the range of the starts."""
import _path  # noqa: F401
import os, csv
import numpy as np
from paths import RESULTS
import input_zones as iz
from input_zones import Zones, DRIVES, CTL, NICE, NEAR, FAR, ctl_range, distance_numbers
from input_zones_figs import observations, _plt, INK, INK2, GRID
from input_starts import OUT, FIGS, FITS, SEEDS

V, A1, S1, S2, TA, OL, RS, AM = range(8)
SH = {V: "visual", A1: "auditory", S1: "somatosensory", S2: "S2/insula", TA: "taste", OL: "olfactory", RS: "retrosplenial", AM: "amygdalocortical"}


def series(z):
    """key -> (drive, freq): every number a finding rests on, per frequency"""
    o = {}
    d = distance_numbers(z)
    o["opposing"], o["distance"], o["against_minus_with"] = d["opposing"], d["mean"], d["against"] - d["withflow"]
    _, _, dist = z.groups("path")
    size, push = z.share("path"); ov = z.overlap("path"); wi = z.within("path"); up = z.upflow("path")
    m = dict(near=dist < NEAR, far=dist > FAR)
    for g in range(8):
        o[f"size {SH[g]}"] = size[..., g].mean(2)
        o[f"up {SH[g]}"] = up[..., g]
        o[f"within {SH[g]}"] = np.median(wi[..., g], 2)
        for q in m:
            o[f"overlap {q} {SH[g]}"] = ov[:, :, m[q][g], g].mean(2)
            o[f"push {q} {SH[g]}"] = push[:, :, m[q][g], g].mean(2)
    o["up total"] = up.sum(-1)
    for q in range(5):
        o[f"up fifth {q + 1}"] = z.upflow("path", z.fifth == q).sum(-1)
    return o


def cat_series(tag):
    z = np.load(os.path.join(RESULTS, f"interplay_combine_all_{tag}.npz"), allow_pickle=True)
    c = np.array([[r["cat"] for r in rr] for rr in z["rows"]])
    return {k: (c == k).mean(1) for k in ("reinforcing", "cancelling", "single source")}


# finding -> the numbers it rests on, with the side the finding claims (+ high, - low)
SLOW = [("categories", "slow flow is mostly reinforcing", [("reinforcing", 1)]),
        ("categories", "few slow patches cancel", [("cancelling", -1)]),
        ("categories", "single-source patches are rare", [("single source", -1)]),
        ("D1", "little of the contribution opposes the net flow", [("opposing", -1)]),
        ("D3", "contributing pieces are 82-88 mm away", [("distance", 0)]),
        ("D4", "opposing pieces are further away", [("against_minus_with", 1)]),
        ("Z1", "visual and somatosensory are the largest groups", [("size visual", 1), ("size somatosensory", 1)]),
        ("Z2", "amygdalocortical contributes little", [("size amygdalocortical", -1)]),
        ("Z3", "four groups' waves are in step with the rest", [(f"overlap {q} {SH[g]}", 1) for g in (V, S1, S2, RS) for q in ("near", "far")]),
        ("Z4", "amygdalocortical waves are opposed, near", [("overlap near amygdalocortical", -1)]),
        ("Z6", "visual and somatosensory push with the flow beyond 80 mm", [("push far visual", 1), ("push far somatosensory", 1)]),
        ("Z7", "amygdalocortical pieces cancel among themselves", [("within amygdalocortical", -1)]),
        ("G1", "flow runs up the gradient", [("up total", 1)]),
        ("G3", "somatosensory pushes up most, visual second", [("up somatosensory", 1), ("up visual", 1)]),
        ("G4", "visual, somatosensory and S2/insula push up more", [("up visual", 1), ("up somatosensory", 1), ("up S2/insula", 1)]),
        ("G5", "amygdalocortical hardly pushes down", [("up amygdalocortical", 1)]),
        ("G6", "retrosplenial pushes up", [("up retrosplenial", 1)]),
        ("G7", "upward flow in the third and fourth fifths", [("up fifth 3", 1), ("up fifth 4", 1)])]
FAST = [("categories", "fast flow is mostly cancelling", [("cancelling", 1)]),
        ("categories", "few fast patches reinforce", [("reinforcing", -1)]),
        ("categories", "single-source patches are rare", [("single source", -1)]),
        ("D2", "much of the contribution opposes the net flow", [("opposing", 1)]),
        ("D3", "contributing pieces are 90-95 mm away", [("distance", 0)]),
        ("D4", "opposing pieces are further away", [("against_minus_with", 1)]),
        ("Z2", "amygdalocortical contributes less", [("size amygdalocortical", -1)]),
        ("Z5", "seven groups' waves are opposed to the rest", [(f"overlap {q} {SH[g]}", -1) for g in (V, A1, S1, S2, TA, RS, AM) for q in ("near", "far")]),
        ("G2", "flow runs up the gradient", [("up total", 1)]),
        ("G3", "somatosensory pushes up most, visual second", [("up somatosensory", 1), ("up visual", 1)]),
        ("G6", "retrosplenial pushes down", [("up retrosplenial", -1)])]


def cmd_check(a):
    seeds = [int(s) for s in a.seeds.split(",")]
    Z = {t: Zones(t) for t, _, _ in FITS}; ZS = {s: Zones(f"start{s}") for s in seeds}
    z0 = Z[FITS[0][0]]; hz = z0.hz
    full = {t: {**series(Z[t])} for t in Z}; fit = {}
    for t, _, _ in FITS:
        fit[t] = {k: v[0] for k, v in full[t].items()} | cat_series(t)
    st = []
    for s in seeds:
        st.append({k: v[0] for k, v in series(ZS[s]).items()} | cat_series(f"start{s}"))
    ctl = {k: v[[DRIVES.index(c) for c in CTL]] for k, v in full[FITS[0][0]].items()}
    cc = [cat_series(f"{FITS[0][0]}_{c}") for c in CTL]
    ctl |= {k: np.array([c[k] for c in cc]) for k in cc[0]}
    L = []; say = lambda s="": (L.append(s), print(s)); rows = []
    early = z0.hz < 0.03
    say(f"{len(seeds)} unfitted starts (seeds {seeds}). Values are means over the bins of a band; for 'below 0.03 Hz' over its "
        f"{early.sum()} bins, and '0.041 Hz' is the one slow bin above it. bins: in how many bins the fitted value is outside the starts' range")
    for band, fm, F in (("slow", z0.slow, SLOW), ("fast", z0.fast, FAST)):
        say(f"\n{band.upper()}")
        for fid, text, keys in F:
            say(f"{fid}  {text}")
            for k, side in keys:
                sv = np.array([s[k] for s in st])                     # (seed, f)
                for t, own, n in FITS:
                    r = [band, fid, text, k, n]; txt = []
                    parts = [("band", fm)] + ([("below 0.03 Hz", early), ("0.041 Hz", fm & ~early)] if band == "slow" else [])
                    for pn, pm in parts:
                        x = fit[t][k][pm].mean(); b = sv[:, pm].mean(1); lo, hi = b.min(), b.max()
                        w = "above" if x > hi else "below" if x < lo else "inside"
                        good = w != "inside" and (side == 0 or w == ("above" if side > 0 else "below"))
                        txt.append(f"{pn}: {x:+.3f} vs {lo:+.3f}..{hi:+.3f} {w.upper() if w == 'inside' else w}" + ("" if good or w == "inside" else " (other side)"))
                        r += [x, lo, hi, w]
                    if own in seeds:
                        txt.append(f"own start {sv[seeds.index(own), fm].mean():+.3f}"); r_own = sv[seeds.index(own), fm].mean()
                    nb = int(((fit[t][k] > sv.max(0)) | (fit[t][k] < sv.min(0)))[fm].sum())
                    txt.append(f"bins {nb}/{fm.sum()}")
                    c = ctl[k][:, fm].mean(1)
                    if t == FITS[0][0]: txt.append(f"controls {c.min():+.3f}..{c.max():+.3f}")
                    say(f"    {k:32s} {n:11s} " + "; ".join(txt))
                    rows.append(r + [""] * (17 - len(r)) + [r_own, nb, int(fm.sum())])
    say("\nThe stage 4 tests run on each start as if it were a fitted input, against six controls made from that start:")
    obs = {s: observations(ZS[s]) for s in seeds}
    for i, o in enumerate(obs[seeds[0]]):
        h = [bool(obs[s][i][2]) for s in seeds]
        say(f"  {o[0]}: passes on {sum(h)} of {len(h)} starts" + (f" (seeds {[s for s, v in zip(seeds, h) if v]})" if any(h) else ""))
    say("\nShare of patches by frequency: reference, other start, [range of the starts], (range of the reference's controls)")
    for i, h in enumerate(hz):
        say(f"  {h:.4f}  " + "   ".join(f"{k}: {fit[FITS[0][0]][k][i]:.0%}, {fit[FITS[1][0]][k][i]:.0%} "
            f"[{min(s[k][i] for s in st):.0%}-{max(s[k][i] for s in st):.0%}] ({ctl[k][:, i].min():.0%}-{ctl[k][:, i].max():.0%})"
            for k in ("reinforcing", "cancelling", "single source")))
    with open(os.path.join(OUT, "starts_check.txt"), "w") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "starts_check.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["band", "id", "finding", "number", "solution"] + [f"{p}_{q}" for p in ("band", "lt0.03Hz", "0.041Hz") for q in ("fitted", "start_min", "start_max", "verdict")]
                   + ["own_start", "bins_outside", "bins"])
        w.writerows([[f"{v:.4f}" if isinstance(v, float) else v for v in r] for r in rows])
    figure(z0, fit, st, ctl)


def figure(z, fit, st, ctl):
    plt = _plt(); fm = z.slow
    keys = [("reinforcing", "Reinforcing patches, %", 100), ("cancelling", "Cancelling patches, %", 100), ("single source", "Single-source patches, %", 100),
            ("opposing", "D1  Opposing the net flow, %", 100), ("distance", "D3  Distance of inputs, mm", 1), ("against_minus_with", "D4  Opposing pieces further by, mm", 1),
            ("size visual", "Z1  Size, visual, %", 100), ("size somatosensory", "Z1  Size, somatosensory, %", 100), ("size amygdalocortical", "Z2  Size, amygdalocortical, %", 100)]
    keys += [(f"overlap far {SH[g]}", f"Z3  Overlap, far, {SH[g]}", 1) for g in (V, S1, S2, RS)]
    keys += [("overlap near amygdalocortical", "Z4  Overlap, near, amygdaloc.", 1), ("push far visual", "Z6  Far push, visual, %", 100), ("push far somatosensory", "Z6  Far push, somatosensory, %", 100),
             ("within amygdalocortical", "Z7  Amygdaloc. power / incoherent", 1), ("up total", "G1  Flow up the gradient, all", 1), ("up visual", "G3-4  Up-gradient, visual", 1),
             ("up somatosensory", "G3-4  Up-gradient, somatosensory", 1), ("up S2/insula", "G4  Up-gradient, S2/insula", 1), ("up amygdalocortical", "G5  Up-gradient, amygdaloc.", 1),
             ("up retrosplenial", "G6  Up-gradient, retrosplenial", 1), ("up fifth 3", "G7  Up-gradient, third fifth", 1), ("up fifth 4", "G7  Up-gradient, fourth fifth", 1)]
    fig, axs = plt.subplots(5, 5, figsize=(15, 13.5))
    for ax, (k, t, sc) in zip(axs.ravel(), keys):
        b = np.array([s[k][fm].mean() for s in st]) * sc; c = ctl[k][:, fm].mean(1) * sc
        f = [fit[t_][k][fm].mean() * sc for t_, _, _ in FITS]
        ax.axhspan(b.min(), b.max(), color="#fbe3d6", lw=0)
        jit = lambda n: np.linspace(-0.16, 0.16, n)
        ax.plot(0 + jit(len(c)), c, "o", color="#9a9a96", ms=5, mec="white", mew=0.6, label="controls (six)")
        ax.plot(1 + jit(len(b)), b, "s", color="#f47230", ms=5, mec="white", mew=0.6, label=f"starts, before fitting ({len(b)})")
        ax.plot([1.92], f[:1], "o", color="#257de0", ms=9, mec="white", label="fitted, reference")
        ax.plot([2.08], f[1:], "D", color="#257de0", ms=7, mec="white", label="fitted, other start")
        ax.set_xlim(-0.5, 2.5); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["controls", "starts", "fitted"], fontsize=8)
        ax.set_title(t, loc="left", fontsize=9); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        lo, hi = ax.get_ylim()
        if lo < 0 < hi: ax.axhline(0, color=INK2, lw=0.8)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, -0.01, "mean over the seven slow bins (0.0045-0.041 Hz); shaded: range of the starts", ha="center", fontsize=9, color=INK2)
    fig.tight_layout()
    p = os.path.join(FIGS, "starts_check_slow.png")
    fig.savefig(p, dpi=150, facecolor="white", bbox_inches="tight"); print("  wrote", p)
