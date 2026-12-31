"""How much the fitted input differs between sheets.

Measures as in docs/framing/logs/a5/a5_compare.py, over all solved frequencies:
  S          Re<S1, S2> / (|S1| |S2|), the whole cross-spectrum
  power      correlation of input power (the diagonal) over pieces and frequencies
  coherence  correlation of |S_ij| / sqrt(S_ii S_jj), off the diagonal
  phase      mean cosine of the phase difference of S_ij, weighted by |S1_ij| |S2_ij|

Writes to docs/framing/sessions/logs/3/: compare_pairs.csv (every pair of solves),
compare_pieces.csv and compare_regions.csv (per input piece, and per Glasser parcel holding the
pieces: how alike its rows of S are to the fsaverage ones, and its share of the input power) and
prints the summary.

  python fit/geometry_compare.py
"""
import _path  # noqa: F401
import csv, itertools, os
import numpy as np

from paths import RESULTS

OUT = os.path.join(os.path.dirname(RESULTS), "docs/framing/sessions/logs/3")
PEOPLE = [f"s{i:02d}" for i in range(1, 11)]
SMALL, LARGE = "fsaverage5x1.0682", "fsaverage5x1.2341"
ALL = ["fsaverage5", "fsaverage5_seed1", SMALL, LARGE] + PEOPLE


def load(tag):
    z = np.load(os.path.join(RESULTS, f"geom_{tag}.npz"), allow_pickle=True)
    return z, np.asarray(z["S"], np.complex128)


def features(S):
    K = S.shape[1]
    off = ~np.eye(K, dtype=bool)
    d = np.maximum(np.einsum("fkk->fk", S).real, 1e-300)
    n = np.sqrt(d[:, :, None] * d[:, None, :])
    return dict(S=S, d=d, coh=(np.abs(S) / n)[:, off], off=S[:, off])


def pair(a, b):
    cs = np.vdot(a["S"], b["S"]).real / (np.linalg.norm(a["S"]) * np.linalg.norm(b["S"]))
    cp = np.corrcoef(a["d"].ravel(), b["d"].ravel())[0, 1]
    cc = np.corrcoef(a["coh"].ravel(), b["coh"].ravel())[0, 1]
    x = np.conj(a["off"]) * b["off"]
    return cs, cp, cc, float(x.real.sum() / np.abs(x).sum())


def main():
    tags = [t for t in ALL if os.path.exists(os.path.join(RESULTS, f"geom_{t}.npz"))]
    F, meta = {}, {}
    for t in tags:
        z, S = load(t)
        if "sims" not in z.files:
            continue
        F[t], meta[t] = features(S), z
        w = np.asarray(z["w"], float)
        Sm = np.einsum("f,fij->ij", w, S)
        ev = np.linalg.eigvalsh(Sm)
        print(f"  {t:<18s} fit {float(z['fit']):.4f}  realised FC {z['sims'].mean():+.4f} "
              f"+- {z['sims'].std():.4f}  field rank {z['ranks'].mean():.1f}  "
              f"input rank {ev.sum()**2/(ev**2).sum():.1f}")
    rows = [(a, b) + pair(F[a], F[b]) for a, b in itertools.combinations(F, 2)]
    with open(os.path.join(OUT, "compare_pairs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "S", "power", "coherence", "phase"])
        w.writerows([r[:2] + tuple(f"{v:.4f}" for v in r[2:]) for r in rows])
    print("\n  against the fsaverage input:      S      power  coherence  phase")
    for r in rows:
        if r[0] == "fsaverage5":
            print(f"    {r[1]:<28s} " + "  ".join(f"{v:+.3f}" for v in r[2:]))

    def summary(name, rr):
        if rr:
            v = np.array([r[2:] for r in rr])
            print(f"  {name} ({len(rr)} pairs): " + "; ".join(
                f"{k} median {np.median(v[:, i]):.3f}, range {v[:, i].min():.3f} to "
                f"{v[:, i].max():.3f}" for i, k in enumerate(("S", "power", "coherence", "phase"))))
    print()
    P = set(PEOPLE)
    summary("person vs fsaverage", [r for r in rows if r[0] == "fsaverage5" and r[1] in P])
    summary("person vs person", [r for r in rows if r[0] in P and r[1] in P])
    for ctl in (SMALL, LARGE):
        summary(f"person vs {ctl}", [r for r in rows if r[0] == ctl and r[1] in P])

    # which pieces change most: each piece's row of S (its power and its cross-spectra with
    # every other piece, all frequencies) against the same row of the fsaverage solve
    tg = [str(x) for x in np.load(os.path.join(RESULTS, "xspec_asc_first_area_100.npz"),
                                  allow_pickle=True)["tags"]]
    R = F["fsaverage5"]

    def rows_like(a, G):
        """Per group (rows of the 0/1 matrix G): the S measure over the group's rows alone."""
        num = G @ np.einsum("fij,fij->i", np.conj(R["S"]), a["S"]).real
        return num / np.sqrt((G @ (np.abs(R["S"]) ** 2).sum((0, 2)))
                             * (G @ (np.abs(a["S"]) ** 2).sum((0, 2))))

    def share(a, z, G):
        p = np.asarray(z["w"], float) @ a["d"]
        return G @ (p / p.sum())
    import individual_mesh
    c = individual_mesh.load("fsaverage5")
    x = np.load(os.path.join(RESULTS, "xspec_asc_first_area_100.npz"), allow_pickle=True)
    own = np.array([np.bincount(c.lab[x["labels"] == i]).argmax() for i in range(len(tg))])
    parcels = sorted(set(own.tolist()))
    print(f"\n  {len(tg)} pieces in {len(parcels)} Glasser parcels")
    others = [t for t in F if t != "fsaverage5"]
    short = lambda n: n.replace("L_", "").replace("_ROI", "")
    for nm, names, G in (("pieces", tg, np.eye(len(tg))),
                         ("regions", [short(c.names[q]) for q in parcels],
                          np.array([(own == q).astype(float) for q in parcels]))):
        cols = [G.sum(1).astype(int), share(R, meta["fsaverage5"], G)] \
            + [rows_like(F[t], G) for t in others] + [share(F[t], meta[t], G) for t in others]
        with open(os.path.join(OUT, f"compare_{nm}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([nm[:-1], "pieces", "share_fsaverage5"] + [f"row_{t}" for t in others]
                       + [f"share_{t}" for t in others])
            for i, n in enumerate(names):
                w.writerow([n, cols[0][i]] + [f"{v[i]:.4f}" for v in cols[1:]])


if __name__ == "__main__":
    main()
