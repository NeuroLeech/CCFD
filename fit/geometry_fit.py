"""Refit the input on another person's cortical sheet, everything else held fixed.

The reference configuration of fit/best_fit.py (uniform medium, 26.5 mm/s, decay 8.33 s, 100
input pieces, unfiltered group FC, 6 mm smoothing, factored solve at rank 20 stopped at 150
evaluations), with the mesh as the only thing that changes. Taken from fsaverage and carried to
every mesh by vertex index: the input profiles, the target and its solve vertices, the 6 mm
smoothing operator. Held in real units: wave speed in mm/s along the sheet, decay, edge
absorption and rotation in seconds, and the 7.25 mm width of the absorbing rim.

With the solver's wave speed set to 1, its time unit is a millimetre of travel, so the damping,
rotation and absorption rates the reference carries are per millimetre and the same numbers
describe the same medium on any sheet. What changes is the step. fsaverage takes 12 steps of
CFL x (its smallest edge) per frame; another mesh takes the smallest number of steps that keeps
within CFL x (its own smallest edge), each shortened so that the distance per frame is exactly
fsaverage's.

  python fit/geometry_fit.py solve s01                    # -> results/geom_s01.npz
  python fit/geometry_fit.py solve fsaverage5 --seed 1 --tag fsaverage5_seed1
  python fit/geometry_fit.py play --mesh s01 --input fsaverage5
"""
import _path  # noqa: F401
import argparse, os, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "4")
import numpy as np

import bo_step, fc_score, individual_mesh, provenance, surface_smooth, timescale, units, xspec
import fluid as fl
from best_fit import BEST_X
from paths import RESULTS

FC = os.path.join(RESULTS, "fc/nobp/group-RBCNKI100nobp_hemi-L_space-fsaverage5_"
                           "mask-glasser_spearmanfc.npy")
PIECES = os.path.join(RESULTS, "xspec_asc_first_area_100.npz")
DECAY_S, LABEL, PAD, NFREQ, NVERT, SECONDS = 8.3333, 4.5, 4096, 192, 2000, 577.0


def medium(cortex, ref, verbose=True):
    """-> dict(p, save, dt, frame_s, v): the reference medium on `cortex`; ref is fsaverage."""
    clock = timescale.plan(4, decay_s=DECAY_S, spread_mm_s=LABEL, verbose=False)
    x = BEST_X.copy()
    x[4:10] = 0.0
    x[0], x[3] = np.log10(clock["damp"]), np.log10(clock["save"])
    p, save0, _ = bo_step.unpack(x, ref)
    p["map_clip"], p["decimate"] = "none", "mean"
    per_frame = fl.CFL * ref.d.min() * save0                  # mm of travel per frame
    save = int(np.ceil(per_frame / (fl.CFL * cortex.d.min()) - 1e-9))
    dt = per_frame / save
    fs = clock["frame_s"]
    out = dict(p=p, save=save, dt=dt, frame_s=fs, v=per_frame / fs,
               impulse_frames=int(np.ceil(7.0 * DECAY_S / fs / 64) * 64))
    if verbose:
        step = fs / save
        print(f"  medium on {cortex.mesh}: {save} steps/frame of {dt:.4f} mm (smallest edge "
              f"{cortex.d.min():.3f} mm), wave speed {out['v']:.2f} mm/s, decay "
              f"{1/(p['sig0']*dt)*step:.3f} s, edge absorption at the rim "
              f"{step/(p['sponge_scale']*fl.SPONGE_STRENGTH_FIXED*dt):.3f} s, inertial period "
              f"{2*np.pi*p['Ld']/dt*step:.0f} s", flush=True)
    return out


def setup(mesh):
    ref = individual_mesh.load("fsaverage5")
    c = individual_mesh.load(mesh)
    assert np.array_equal(c.old, ref.old)
    t = fc_score.FCTarget(ref, fc_path=FC, centre="double", verbose=False)
    P = np.asarray(np.load(PIECES, allow_pickle=True)["profiles"], np.float32)
    K = surface_smooth.smoothing_matrix(ref, 6.0)
    return ref, c, t, P, K


_W = {}


def _init(*a):
    _W["a"] = a


def _play(A):
    c, t, P, K, m, kern = _W["a"]
    r = xspec.score_realisation(
        c, t, m["p"], A, save=m["save"], profiles=P, kernel=kern, smooth=K, diagnostics=False,
        run_fn=lambda d, n, s: fl.run(c, d, m["p"], n, s, dt=m["dt"]))
    return r["sim"], t.effective_rank(r["frames"][t.burn:])


def play(S, idx, c, t, P, K, m, draws=4):
    """Realise S on mesh c and score it: -> (FC score per draw, field rank per draw). Draw d
    uses seed 1000 + d, as best_fit does, so the same S gets the same drive on every mesh."""
    import multiprocessing as mp
    kern = units.smoothing_kernel(timescale.bold_fwhm_frames(m["frame_s"], verbose=False))
    n = timescale.frames_for(SECONDS, m["frame_s"])
    As = [xspec.realise(S, idx, n, ref_frames=PAD, seed=1000 + d) for d in range(draws)]
    old = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    os.environ.update({k: "1" for k in old})
    with mp.get_context("spawn").Pool(min(4, draws), _init, (c, t, P, K, m, kern)) as pool:
        os.environ.update({k: v for k, v in old.items() if v})
        res = pool.map(_play, As, chunksize=1)
    return np.array([r[0] for r in res]), np.array([r[1] for r in res])


def solve(a):
    t0 = time.time()
    tag = a.tag or a.mesh
    ref, c, t, P, K = setup(a.mesh)
    m = medium(c, ref)
    sub = xspec.medoid_subset(t, NVERT)
    iu = np.triu_indices(len(sub), 1)
    raw = np.asarray(t.target_fc()[np.ix_(sub, sub)], np.float64)
    raw = raw - raw.mean(0, keepdims=True) - raw.mean(1, keepdims=True) + raw.mean()
    Kr = K[np.asarray(t.cols[sub], np.int64)]
    keep = np.unique(np.concatenate([np.asarray(t.cols[sub], np.int64), Kr.indices]))
    resp = xspec.impulse_responses(c, list(range(len(P))), m["p"],
                                   m["impulse_frames"] * m["save"], m["save"], profiles=P,
                                   verbose=False, workers=a.workers, keep=keep, dt=m["dt"],
                                   cache=a.cache)
    kern = units.smoothing_kernel(timescale.bold_fwhm_frames(m["frame_s"], verbose=False))
    Hk, w, idx = xspec.transfer(resp, np.arange(len(keep)), NFREQ, kernel=kern, n=PAD)
    del resp
    H = np.stack([np.asarray(Kr[:, keep] @ Hk[f]) for f in range(len(idx))]).astype(Hk.dtype)
    H = np.ascontiguousarray(H)
    del Hk
    print(f"  transfer {H.shape} [{time.time()-t0:.0f}s]", flush=True)
    tr = []
    S, C, _ = xspec.solve_factor(H, w, xspec.normal_scores(raw, iu), rank=20, maxfun=150,
                                 seed=a.seed, trace=tr, log_every=30, return_factor=True)
    fit = float(tr[-1]["final"])
    del H, C
    print(f"  solved, fit {fit:.4f} on the {NVERT} solve vertices [{time.time()-t0:.0f}s]",
          flush=True)
    path = os.path.join(RESULTS, f"geom_{tag}.npz")
    base = dict(S=S, idx=idx, w=w, fit=fit, mesh=a.mesh, seed=a.seed, save=m["save"],
                dt=m["dt"], v=m["v"], frame_s=m["frame_s"], pad=PAD, **provenance.stamp(a))
    np.savez(path, **base)
    sims, rk = play(S, idx, c, t, P, K, m)
    np.savez(path, **base, sims=sims, ranks=rk)
    print(f"  RESULT solve {tag}: fit {fit:.4f}, realised FC {sims.mean():+.4f} +- "
          f"{sims.std():.4f} (4 draws), effective rank {rk.mean():.1f} "
          f"[{time.time()-t0:.0f}s]", flush=True)


def play_main(a):
    _, c, t, P, K = setup(a.mesh)
    ref = individual_mesh.load("fsaverage5")
    m = medium(c, ref)
    z = np.load(os.path.join(RESULTS, f"geom_{a.input}.npz"), allow_pickle=True)
    sims, rk = play(z["S"], z["idx"], c, t, P, K, m)
    print(f"  RESULT play input {a.input} on {a.mesh}: realised FC {sims.mean():+.4f} +- "
          f"{sims.std():.4f} (4 draws), effective rank {rk.mean():.1f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("solve")
    q.add_argument("mesh"); q.add_argument("--tag", default="")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--workers", type=int, default=3)
    q.add_argument("--cache", action="store_true", help="keep the impulse responses on disk")
    q = sp.add_parser("play")
    q.add_argument("--mesh", required=True); q.add_argument("--input", required=True)
    a = ap.parse_args()
    solve(a) if a.cmd == "solve" else play_main(a)
