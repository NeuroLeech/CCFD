"""The fitted inputs of the uniform medium and two graded media: how alike, and swapped.

  python fit/graded_inputs.py compare   # S, power, coherence, phase: all frequencies, by band, by region
  python fit/graded_inputs.py swap      # each input played in each medium, 16 draws; resumable

Measures as in docs/framing/logs/a5/a5_compare.py; the per-region measure as in the geometry
strand's fit/geometry_compare.py (a region's rows of S: its power and its cross-spectra with every
piece). Everything is written to docs/framing/sessions/logs/1/."""
import _path  # noqa: F401
import csv, itertools, json, os, sys
import multiprocessing as mp
import numpy as np

from paths import ROOT, RESULTS

OUT = os.path.join(ROOT, "docs/framing/sessions/logs/1")
TAGS = ["nobp_sm6_s3_box", "gm_c1", "gm_c2"]
NAME = {"nobp_sm6_s3_box": "uniform", "gm_c1": "gm_c1", "gm_c2": "gm_c2"}
# the bands of results/fc/nobp/bands, the lowest extended to the lowest solved bin; the last is
# above the fMRI sampling limit
BANDS = [(0, .01), (.01, .03), (.03, .08), (.08, .2), (.2, .775), (.775, 9)]
FITTED = (.03, .775)      # outside it the inputs are still close to the solver's random start, see compare()
SEEDS = range(5000, 5016)
GROUP = {"LGN_V1": "V1 (visual)", "MGv_A1": "A1 (auditory)", "VPL_S1": "S1 (touch)", "VPI_S2": "S2, insula",
         "VPMpc_taste": "taste", "olfactory": "olfactory", "AVAM_retrospl": "retrosplenial",
         "amygdala": "amygdalocortical"}


def load(tag):
    return np.load(os.path.join(RESULTS, f"xspec_{tag}.npz"), allow_pickle=True)


def measures(A, B):
    K = A.shape[1]; off = ~np.eye(K, dtype=bool)
    cs = np.vdot(A, B).real / (np.linalg.norm(A) * np.linalg.norm(B))
    dA, dB = (np.maximum(np.einsum("fkk->fk", S).real, 1e-300) for S in (A, B))
    coh = lambda S, d: (np.abs(S) / np.sqrt(d[:, :, None] * d[:, None, :]))[:, off].ravel()
    x = (np.conj(A) * B)[:, off]
    return (cs, np.corrcoef(dA.ravel(), dB.ravel())[0, 1], np.corrcoef(coh(A, dA), coh(B, dB))[0, 1],
            float(x.real.sum() / np.abs(x).sum()))


def compare():
    import xspec
    from mesh_cache import load_cortex
    from ascending_basis import FIRST_GROUPS, _names
    Z = {t: load(t) for t in TAGS}
    S = {t: np.asarray(xspec.load_S(Z[t]), np.complex128) for t in TAGS}
    z = Z[TAGS[0]]
    for t in TAGS[1:]:
        assert np.array_equal(z["idx"], Z[t]["idx"]) and np.array_equal(z["profiles"], Z[t]["profiles"])
    hz = z["idx"] / (float(z["pad"]) * float(z["frame_s"])); w = np.asarray(z["H_w"], float)
    with open(os.path.join(OUT, "inputs_pairs.csv"), "w", newline="") as f:
        o = csv.writer(f); o.writerow(["a", "b", "band_hz", "bins", "S", "power", "coherence", "phase"])
        for a, b in itertools.combinations(TAGS, 2):
            print(f"\n  {NAME[a]} and {NAME[b]}:      S     power  coherence  phase")
            for lo, hi in [(0, 9), FITTED] + BANDS:
                m = (hz >= lo) & (hz < hi)
                lab = "all" if (lo, hi) == (0, 9) else f"<{hi}" if lo == 0 else f">{lo}" if hi == 9 else f"{lo}-{hi}"
                v = measures(S[a][m], S[b][m])
                o.writerow([NAME[a], NAME[b], lab, m.sum()] + [f"{x:.4f}" for x in v])
                print(f"    {lab:<10s} ({m.sum():3d} bins) " + "  ".join(f"{x:+.3f}" for x in v))
    print("\n  share of input power (weighted by bin width) / of |S|^2, by band")
    for t in TAGS:
        p = np.einsum("fkk->f", S[t]).real * w; q = (np.abs(S[t]) ** 2).sum((1, 2))
        print(f"    {NAME[t]:<8s} " + "  ".join(
            f"{p[m].sum() / p.sum():.3f}/{q[m].sum() / q.sum():.3f}" for m in ((hz >= lo) & (hz < hi) for lo, hi in BANDS)))

    # the same start for all three solves (factor seed 0), as xspec.solve_factor draws it
    nf, K, rk = Z[TAGS[0]]["S_L"].shape
    v = np.random.default_rng(0).standard_normal(2 * nf * K * rk); h = nf * K * rk
    L = (v[:h] + 1j * v[h:]).reshape(nf, K, rk); S0 = np.einsum("fir,fjr->fij", L, L.conj())
    print("\n  S correlation of each fitted input with the solver's random start, median over bins, by band")
    for t in TAGS:
        q = np.array([np.vdot(S0[f], S[t][f]).real / np.linalg.norm(S0[f]) / np.linalg.norm(S[t][f]) for f in range(nf)])
        print(f"    {NAME[t]:<8s} " + "  ".join(f"{np.median(q[(hz >= lo) & (hz < hi)]):.3f}" for lo, hi in BANDS))

    c = load_cortex("fsaverage5", verbose=False); nm = _names(c)
    own = [nm[np.bincount(c.lab[z["labels"] == i]).argmax()] for i in range(len(z["tags"]))]
    where = {p: g for g, ps in FIRST_GROUPS.items() for p in ps}
    share = {t: (lambda p: p / p.sum())(w @ np.einsum("fkk->fk", S[t]).real) for t in TAGS}

    def like(a, b, m):
        num = np.einsum("fij,fij->i", np.conj(S[a]), S[b]).real[m].sum()
        return num / np.sqrt((np.abs(S[a][:, m]) ** 2).sum() * (np.abs(S[b][:, m]) ** 2).sum())
    pairs = list(itertools.combinations(TAGS, 2))
    for name, lab, keys in (("groups", [where[p] for p in own], list(FIRST_GROUPS)),
                            ("parcels", own, [p for ps in FIRST_GROUPS.values() for p in ps])):
        lab = np.array(lab)
        rows = []
        for k in keys:
            m = lab == k
            if not m.any():
                print("  no piece in", k); continue
            rows.append([GROUP.get(k, k), GROUP[where.get(k, k)], int(m.sum())] + [like(a, b, m) for a, b in pairs]
                        + [share[t][m].sum() for t in TAGS])
        with open(os.path.join(OUT, f"inputs_{name}.csv"), "w", newline="") as f:
            o = csv.writer(f)
            o.writerow([name[:-1], "group", "pieces"] + [f"S_{NAME[a]}_{NAME[b]}" for a, b in pairs]
                       + [f"share_{NAME[t]}" for t in TAGS])
            o.writerows([r[:3] + [f"{v:.4f}" for v in r[3:]] for r in rows])
        print(f"\n  {name}, {len(rows)}: pieces; S uniform-c1, uniform-c2, c1-c2; share of power uniform, c1, c2 (%)")
        for r in sorted(rows, key=lambda r: r[3] + r[4]):
            print(f"    {r[0]:<18s} {r[2]:3d}   " + "  ".join(f"{v:+.3f}" for v in r[3:6]) + "   "
                  + "  ".join(f"{100 * v:5.2f}" for v in r[6:]))


_W = {}


def _play(job):
    src, med, seed = job
    import xspec, bo_step, units, timescale, surface_smooth, fc_score
    from mesh_cache import load_cortex
    if "c" not in _W:
        z = load(TAGS[0])
        _W["c"] = load_cortex("fsaverage5", verbose=False)
        _W["t"] = fc_score.FCTarget(_W["c"], fc_path=os.path.join(ROOT, str(z["fc_path"])), centre="double", verbose=False)
    c, t = _W["c"], _W["t"]
    zi, zm = load(src), load(med)
    assert float(zi["frame_s"]) == float(zm["frame_s"])
    p, save, _ = bo_step.unpack(np.array(zm["x"], float), c)
    p["map_clip"], p["decimate"] = str(zm["map_clip"]), str(zm["decimate"])
    A = xspec.realise(xspec.load_S(zi), zi["idx"], int(zi["realise_frames"]), ref_frames=int(zi["ref_frames"]), seed=seed)
    r = xspec.score_realisation(c, t, p, A, save=save, profiles=zm["profiles"], diagnostics=False,
                                kernel=units.smoothing_kernel(timescale.bold_fwhm_frames(float(zm["frame_s"]), verbose=False)),
                                smooth=surface_smooth.smoothing_matrix(c, float(zm["smooth_fwhm"])))
    return src, med, seed, r["sim"]


def swap():
    """The cells off the diagonal. Those on it were scored on the same draws by fresh_draws.py;
    the first draw of each is repeated here and must agree."""
    path = os.path.join(OUT, "inputs_swap.json")
    R = json.load(open(path)) if os.path.exists(path) else {}
    D = json.load(open(os.path.join(OUT, "fresh_draws.json")))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    jobs = [(t, t, SEEDS[0]) for t in TAGS] + [(a, b, s) for s in SEEDS for a in TAGS for b in TAGS if a != b]
    jobs = [j for j in jobs if str(j[2]) not in R.get(f"{j[0]}|{j[1]}", {})]
    with mp.get_context("spawn").Pool(3) as pool:
        for a, b, s, sim in pool.imap_unordered(_play, jobs):
            R.setdefault(f"{a}|{b}", {})[str(s)] = sim
            json.dump(R, open(path, "w"), indent=1)
            chk = f"   (fresh_draws.json: {D[a][str(s)]:+.4f})" if a == b else ""
            print(f"  input {NAME[a]:<8s} in medium {NAME[b]:<8s} draw {s}: {sim:+.4f}{chk}", flush=True)
            assert a != b or abs(sim - D[a][str(s)]) < 1e-6
    V = {(a, b): np.array([(D[a] if a == b else R[f"{a}|{b}"])[str(s)] for s in SEEDS]) for a in TAGS for b in TAGS}
    print(f"\n  RESULT mean +- sd over {len(SEEDS)} draws; rows: input fitted in; columns: medium played in")
    with open(os.path.join(OUT, "inputs_swap.csv"), "w", newline="") as f:
        o = csv.writer(f); o.writerow(["input", "medium", "mean", "sd", "draws"])
        for a in TAGS:
            print(f"    {NAME[a]:<8s} " + "   ".join(f"{V[a, b].mean():.4f} +- {V[a, b].std(ddof=1):.4f}" for b in TAGS))
            o.writerows([NAME[a], NAME[b], f"{V[a, b].mean():.4f}", f"{V[a, b].std(ddof=1):.4f}", len(SEEDS)] for b in TAGS)


if __name__ == "__main__":
    {"compare": compare, "swap": swap}[sys.argv[1]]()
