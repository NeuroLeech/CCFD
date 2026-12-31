"""Score saved solves on fresh random draws, the same draw seeds for every solve.

best_fit scores draws 1000, 1001, ...; these start at 5000, so none of them was seen when a
medium was chosen. Everything else is as best_fit scores (Spearman on double-centred FC).

  python fit/fresh_draws.py --tags nobp_sm6_s3_box,gm_best1 --draws 8 --out FILE.json
"""
import _path  # noqa: F401
import os, json, argparse
import multiprocessing as mp
import numpy as np

from paths import ROOT, RESULTS

_W = {}


def _one(job):
    tag, seed = job
    import xspec, bo_step, units, timescale, surface_smooth, fc_score
    from mesh_cache import load_cortex
    z = np.load(os.path.join(RESULTS, f"xspec_{tag}.npz"), allow_pickle=True)
    if "c" not in _W:
        _W["c"] = load_cortex("fsaverage5", verbose=False)
        _W["t"] = fc_score.FCTarget(_W["c"], fc_path=os.path.join(ROOT, str(z["fc_path"])), centre="double", verbose=False)
    c, t = _W["c"], _W["t"]
    p, save, _ = bo_step.unpack(np.array(z["x"], float), c)
    p["map_clip"], p["decimate"] = str(z["map_clip"]), str(z["decimate"])
    A = xspec.realise(xspec.load_S(z), z["idx"], int(z["realise_frames"]), ref_frames=int(z["ref_frames"]), seed=seed)
    r = xspec.score_realisation(c, t, p, A, save=save, profiles=z["profiles"], diagnostics=False,
                                kernel=units.smoothing_kernel(timescale.bold_fwhm_frames(float(z["frame_s"]))),
                                smooth=surface_smooth.smoothing_matrix(c, float(z["smooth_fwhm"])))
    return tag, seed, r["sim"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tags", required=True)
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--first-seed", type=int, default=5000, dest="first")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tags = a.tags.split(",")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    res = {t: {} for t in tags}
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for tag, seed, sim in pool.imap_unordered(_one, [(t, a.first + d) for d in range(a.draws) for t in tags]):
            res[tag][seed] = sim
            json.dump(res, open(a.out, "w"), indent=1)
            print(f"  {tag} draw {seed}: {sim:+.4f}", flush=True)
    V = {t: np.array([res[t][s] for s in sorted(res[t])]) for t in tags}
    for t in tags:
        print(f"  {t:<28s} {V[t].mean():+.4f} +- {V[t].std(ddof=1):.4f} (sd over {len(V[t])} draws)")
        if t != tags[0]:
            d = V[t] - V[tags[0]]
            print(f"  {'minus ' + tags[0]:<28s} {d.mean():+.4f}, sd of the paired differences {d.std(ddof=1):.4f}, "
                  f"standard error {d.std(ddof=1) / np.sqrt(len(d)):.4f}, higher in {(d > 0).sum()} of {len(d)} draws")


if __name__ == "__main__":
    main()
