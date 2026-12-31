"""How far a fitted input moved from where its descent started, nonlinear against linear.

Two torch_fit runs from the same start, with the same draws and settings, differ only in whether
the nonlinear terms are on. For each saved step of each run this gives, against the common start
and against the other run at the same step:
  S            correlation of the cross-spectra, Re<S1,S2> / (|S1| |S2|)
  power        correlation of input power, over inputs and frequencies
  coherence    correlation of the coherence magnitudes |S_ij| / sqrt(S_ii S_jj), off-diagonal
  phase        mean cosine of the phase difference of S_ij, weighted by |S1_ij| |S2_ij|
as docs/framing/logs/a5/a5_compare.py defines them, over all solved frequencies and by band; and
the change of each input's row of S.

  python analysis/nl_move.py --ref grclip100_nolag --nl <tag> --lin <tag> --name 15x
"""
import _path  # noqa: F401  - puts the sibling code folders on sys.path
import argparse, glob, os, re
import numpy as np

from paths import RESULTS, ROOT
import xspec

BANDS = ((0, 10, "all"), (0, 0.01, "below 0.01 Hz"), (0.01, 0.08, "0.01-0.08 Hz"),
         (0.08, 0.2, "0.08-0.2 Hz"), (0.2, 10, "above 0.2 Hz"))
LOGS = os.path.join(ROOT, "docs/framing/sessions/logs/2")
FIGS = os.path.join(ROOT, "docs/figures/sessions/2")


def compare(A, B):
    """-> (S, power, coherence, phase) for two (nf, K, K) cross-spectra."""
    off = ~np.eye(A.shape[1], dtype=bool)
    cS = np.vdot(A, B).real / (np.linalg.norm(A) * np.linalg.norm(B))
    dA, dB = np.einsum("fkk->fk", A).real, np.einsum("fkk->fk", B).real
    nA = np.sqrt(np.maximum(dA[:, :, None] * dA[:, None, :], 1e-300))[:, off]
    nB = np.sqrt(np.maximum(dB[:, :, None] * dB[:, None, :], 1e-300))[:, off]
    A, B = A[:, off], B[:, off]
    w = np.abs(A) * np.abs(B)
    return (cS, np.corrcoef(dA.ravel(), dB.ravel())[0, 1],
            np.corrcoef((np.abs(A) / nA).ravel(), (np.abs(B) / nB).ravel())[0, 1],
            float((A * B.conj()).real.sum() / w.sum()))


def load(tag):
    """-> {step: S} from the run's dumps."""
    out = {}
    for f in glob.glob(os.path.join(RESULTS, f"torchfit_{tag}_it*.npz")):
        G = np.load(f)["G"].astype(np.complex128)
        out[int(re.search(r"_it(\d+)\.npz$", f).group(1))] = np.einsum("fab,fcb->fac", G, G.conj())
    return dict(sorted(out.items()))


def group(tag):
    """Anatomical group of an input's label."""
    t = tag.replace("G_", "")
    for g, pre in (("visual (V1, ProS)", ("V1", "ProS")), ("auditory (A1)", ("A1", "43aud")),
                   ("retrosplenial (RSC, PreS)", ("RSC", "PreS")),
                   ("amygdalocortical", ("OFC", "pOFC", "25", "s32", "EC", "PeEc", "TG")),
                   ("insula, S2", ("OP", "PoI", "PI", "S_II", "PV", "VIP")),
                   ("taste, olfactory", ("AAIC", "AVI", "Pir")),
                   ("somatosensory (3a, 3b, 1, 2)", ("3", "1", "2"))):
        if t.startswith(pre):
            return g
    return "other"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", required=True)
    ap.add_argument("--nl", required=True)
    ap.add_argument("--lin", required=True)
    ap.add_argument("--name", required=True, help="stem of the outputs")
    a = ap.parse_args()
    z = np.load(os.path.join(RESULTS, f"xspec_{a.ref}.npz"), allow_pickle=True)
    hz = z["idx"] / (float(z["ref_frames"]) * float(z["frame_s"]))
    tags = [str(t) for t in z["tags"]]
    nl, lin = load(a.nl), load(a.lin)
    S0 = np.asarray(xspec.load_S(z), np.complex128)
    out = open(os.path.join(LOGS, f"move_{a.name}.txt"), "w")

    def say(s=""):
        print(s); out.write(s + "\n")
    say(f"start {a.ref}; nonlinear {a.nl}; linear {a.lin}; {len(hz)} frequencies, {len(tags)} inputs")
    assert compare(S0, nl[0])[0] > 0.9999 and compare(S0, lin[0])[0] > 0.9999
    steps = [s for s in nl if s in lin and s > 0]
    curves = {}
    for lo, hi, nm in BANDS:
        k = (hz >= lo) & (hz < hi)
        say(f"\n{nm} ({k.sum()} frequencies; {np.einsum('fkk->', S0[k]).real / np.einsum('fkk->', S0).real:.0%} "
            f"of the starting input's power)")
        say("  step | nonlinear vs start: S power coherence phase | linear vs start | nonlinear vs linear")
        for s in steps:
            r = [compare(x[k], y[k]) for x, y in ((nl[s], S0), (lin[s], S0), (nl[s], lin[s]))]
            curves[nm, s] = r
            say(f"  {s:4d} | " + " | ".join(" ".join(f"{v:+.3f}" for v in q) for q in r))

    unit = lambda S: S / np.linalg.norm(S)          # |difference| of two then depends on their S correlation alone
    e = steps[-1]
    D = {"nonlinear - start": unit(nl[e]) - unit(S0), "linear - start": unit(lin[e]) - unit(S0),
         "nonlinear - linear": unit(nl[e]) - unit(lin[e])}
    say(f"\nwhere the change lies at step {e} (each S scaled to unit norm): share of |change|^2")
    for nm, d in D.items():
        tot = np.linalg.norm(d) ** 2
        say(f"  {nm:20s} size |change|/|start| {np.sqrt(tot) / np.linalg.norm(unit(S0)):.3f};  "
            + ";  ".join(f"{b[2]} {np.linalg.norm(d[(hz >= b[0]) & (hz < b[1])]) ** 2 / tot:.0%}" for b in BANDS[1:]))

    say(f"\npower by band, share of each input's total: start, nonlinear, linear; and at the start, the share of "
        "|S|^2 that is off-diagonal, i.e. shared between inputs")
    off = ~np.eye(len(tags), dtype=bool)
    for lo, hi, nm in BANDS[1:]:
        k = (hz >= lo) & (hz < hi)
        say(f"  {nm:14s} " + ", ".join(f"{np.einsum('fkk->', x[k]).real / np.einsum('fkk->', x).real:.1%}"
                                       for x in (S0, nl[e], lin[e]))
            + f"; {(np.abs(S0[k][:, off]) ** 2).sum() / (np.abs(S0[k]) ** 2).sum():.1%}")
    say(f"\nby input at step {e}: |change of its row of S| / |its row at the start|, all frequencies")
    base = np.linalg.norm(unit(S0), axis=(0, 2))
    row = {nm: np.linalg.norm(d, axis=(0, 2)) / base for nm, d in D.items()}
    kb = (hz >= 0.01) & (hz < 0.08)                 # input power within the scored band, summing to 1
    pw = lambda S: np.einsum("fkk->k", S[kb]).real / np.einsum("fkk->", S[kb]).real
    db = {"nonlinear": 10 * np.log10(pw(nl[e]) / pw(S0)), "linear": 10 * np.log10(pw(lin[e]) / pw(S0))}
    gs = np.array([group(t) for t in tags])
    say("  group: inputs, share of starting 0.01-0.08 Hz power | median row change nonlinear, linear, between them | "
        "0.01-0.08 Hz power change of the group (dB) nonlinear, linear")
    for g in sorted(set(gs), key=lambda g: -np.median(row["nonlinear - linear"][gs == g])):
        m = gs == g
        say(f"  {g:30s} {m.sum():3d}, {pw(S0)[m].sum():4.0%} | "
            + ", ".join(f"{np.median(row[n][m]):.2f}" for n in D) + " | "
            + ", ".join(f"{10 * np.log10(pw(x)[m].sum() / pw(S0)[m].sum()):+.2f}" for x in (nl[e], lin[e])))
    say("  the ten inputs that differ most between the two runs: row change nonlinear, linear, between; "
        "0.01-0.08 Hz power change (dB) nonlinear, linear")
    for i in np.argsort(-row["nonlinear - linear"])[:10]:
        say(f"  {tags[i]:12s} " + ", ".join(f"{row[n][i]:.2f}" for n in D)
            + f"; {db['nonlinear'][i]:+.2f}, {db['linear'][i]:+.2f}")
    say(f"  correlation over inputs of the row change, nonlinear with linear: "
        f"{np.corrcoef(row['nonlinear - start'], row['linear - start'])[0, 1]:+.2f}")
    np.savez(os.path.join(LOGS, f"move_{a.name}.npz"), steps=steps, hz=hz, tags=tags,
             row_nl=row["nonlinear - start"], row_lin=row["linear - start"],
             row_between=row["nonlinear - linear"], db_nl=db["nonlinear"], db_lin=db["linear"],
             bands=[b[2] for b in BANDS],
             curves=np.array([[curves[b[2], s] for s in steps] for b in BANDS]))


if __name__ == "__main__":
    main()
