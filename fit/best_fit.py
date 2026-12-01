"""Reproduce the current best fit: 47 sensory pieces, solved cross-spectrum, one number.

Everything the result depends on is here rather than spread across scratch scripts:
the medium (per-step units, from the bo_step search), the region split, the zero-padded
transfer function, the rank-transformed target, the realisation and the score.

  python fit/best_fit.py                          # the current best configuration
  python fit/best_fit.py --frames 2240 --draws 3  # longer realisation
  python fit/best_fit.py --rank-iters 4           # iterate the solve on the model's ranks
"""
import _path  # noqa: F401  - puts the sibling code folders on sys.path
import os, sys, time, argparse
import numpy as np

import provenance
from mesh_cache import load_cortex
import fc_score
from fc_moran import MoranMatch
from paths import RESULTS
import xspec, bo_step, subparcels, regimes, units, surface_smooth

# the bo_step winner, in per-step units: damping, rotation, boundary absorption, cadence,
# then the six speed/damping map coefficients
BEST_X = np.array([np.log10(6.2e-4), np.log10(1.1e-5), np.log10(1.8e-3), np.log10(33),
                   -0.30, -0.05, 0.01, -0.03, 0.35, 0.35])
PAD, NFREQ, NVERT = 1120, 192, 1000

# The best sensory-only configuration, pinned rather than reconstructed from a shell
# history. Everything here is an OVERRIDE of BEST_X or of an argparse default, because
# the bo_step search that produced BEST_X predates both the damping sweep and the
# whitened solve and has not been re-run against them.
#
# The select grid runs past 400 deliberately. Before whitening the realised score peaked
# around 50 and fell away, so the grid stopped at 400; WITH whitening the curve is not an
# inverted U at all - 10/25/50/100/200/400 gives .5411/.5840/.5905/.5898/.5870/.5987, and
# the pick landed on the top of the grid with the peak possibly beyond it.
#
# impulse_frames is not cosmetic. The field's decay time is 1/(damping per step * save),
# which at 2e-4 and save=33 is ~152 frames, and an impulse window shorter than that
# truncates the response - so H would describe a system nobody simulates. 560 is the
# window diag_residual.py and solver_test.py already use for this damping.
BEST = dict(damp=2e-4, whiten=1e-3, impulse_frames=560, regions="sensory", split=50,
            select_iters="25,50,100,200,400,800,1600", frames=4480, draws=3)


normal_scores = xspec.normal_scores          # lives in xspec so bo_step can use it too
region_set = subparcels.region_set           # lives in subparcels for the same reason


def quantile_match(target_edges, model_edges):
    """Re-express the target in the model's own value scale: rank the target, then read
    off the model's quantile at that rank. Pearson against this tracks Spearman against
    the raw target far more closely, which is what the score actually measures."""
    order = np.argsort(np.argsort(target_edges))
    return np.sort(model_edges)[order]


def regime_deltas(R, span, which="sulc", target="speed", base=None, verbose=True):
    """R regimes differing along ONE map, in ONE of speed or damping.

    Deliberately minimal. The first version moved two maps at once on both speed and
    damping and also scaled global damping, which made every regime differ from the base
    in four ways and left nothing to attribute a result to. Here a regime is the base
    medium with a single coefficient shifted, so R media lie on one line through
    parameter space and the only question is what moving along that line does.

    Offsets are clipped to fluid.COEF_LIM. The base medium sits inside the box bo_step
    searched, and span 0.30 on a coefficient already at -0.30 would put one regime at
    -0.60 - a medium never validated as sensible, and outside the range the incumbent was
    tuned in."""
    import fluid as fl
    if R == 1:
        return [{}]
    j = list(fl.MAPS_DEFAULT).index(which)
    key = "da" if target == "speed" else "db"
    b0 = np.asarray((base or {}).get("a" if target == "speed" else "b", np.zeros(3)), float)
    out, clipped = [], False
    for v in np.linspace(-1.0, 1.0, R):
        off = np.zeros(3)
        want = b0[j] + span * v
        got = float(np.clip(want, -fl.COEF_LIM, fl.COEF_LIM))
        clipped |= abs(got - want) > 1e-12
        off[j] = got - b0[j]
        out.append({key: off})
    if verbose:
        coefs = [b0[j] + d[key][j] for d in out]
        print(f"  regimes vary {target} with {which}: coefficient "
              f"{np.array2string(np.array(coefs), precision=3)} "
              f"(base {b0[j]:+.3f}, limit +-{fl.COEF_LIM})"
              + ("  [CLIPPED]" if clipped else ""))
    return out


def held_out_score(t, frames, val, val_raw_ranks):
    """Spearman of the SIMULATED FC against the target, on vertices the solve never saw.

    Centred the same way the reported score is. The centring is a FULL-matrix operation -
    row means over all 9,217 vertices - so it cannot be done from the held-out block
    alone; the means come from the whole Z, exactly as fc_score.model_edges does it.
    Scoring an un-centred block against a centred target would make the selection
    criterion a different quantity from the thing being selected for."""
    from scipy.stats import rankdata
    Z, _ = t.model_z(frames)
    T, V = Z.shape[1], Z.shape[0]
    Zv = Z[val]
    F = (Zv @ Zv.T) / T
    if t.centre == "double":
        ssum = Z.sum(0)
        diag = (Z * Z).sum(1) / T
        m = ((Z @ ssum) / T - diag) / (V - 1)
        grand = (float(ssum @ ssum) / T - float(diag.sum())) / (V * (V - 1))
        F = F - m[val][:, None] - m[val][None, :] + grand
    iu = np.triu_indices(len(val), 1)
    r = rankdata(F[iu])
    r = (r - r.mean()) / max(r.std(), 1e-30)
    return float(r @ val_raw_ranks / len(r))


def select_iters(a, c, t, p, P, H, w, idx, ref_frames, save, val, val_Ct, Tgt, nb,
                 sched_f, ps, dt, kern, cpl, Lw=None, keep_f=None, spec=None,
                 band=None, frame_s=None, segment=None, hrf=False):
    """Choose where to stop the solve, by simulating at each candidate and scoring on
    held-out vertices.

    This is more expensive than a criterion evaluated inside the solve, and it is what the
    measurements say is needed. The solve objective rises monotonically for at least 4,000
    steps; the covariance match on held-out vertices peaks around 130; the realised score
    peaks around 25. Two effects compound - the predicted covariance overfits the solve
    vertices, AND the simulation reproduces its own prediction less faithfully as the
    input collapses to fewer modes (fidelity 0.945 down to 0.927 across the sweep). Only a
    realised, held-out number sees both, so only that can be used to pick between
    configurations."""
    from scipy.stats import rankdata
    iu = np.triu_indices(len(val), 1)
    raw_v = np.asarray(val_Ct)[iu]
    yv = rankdata(raw_v)
    yv = (yv - yv.mean()) / max(yv.std(), 1e-30)
    cands = sorted(int(x) for x in a.select_iters.split(",") if x.strip())
    print(f"  selecting the stopping point over {cands}, by realised score on "
          f"{len(val)} held-out vertices at {a.select_frames} frames:")
    scores = {}
    for n in cands:
        S, _ = xspec.solve(H, w, Tgt, iters=n, verbose=False, nblock=nb,
                           share=a.share_input, freq_keep=keep_f, spec=spec)
        if Lw is not None:
            S = xspec.unwhiten(S, Lw)
        if nb == 1:
            A = xspec.realise(S, idx, a.select_frames, ref_frames=ref_frames, seed=7)
            run_fn = None
        else:
            sf = sched_f[:a.select_frames]
            A = regimes.realise_switching(S, idx, a.select_frames, ref_frames, nb, sf,
                                          w=w, seed=7)
            steps = np.repeat(sf, save)
            run_fn = (lambda dr, ns, sv: regimes.run_switching(
                c, dr, ps, steps[:ns], ns, sv, dt))
        if cpl is not None and run_fn is None:
            run_fn = lambda dr, ns, sv: bo_step.fl.run(c, dr, p, ns, sv, coupling=cpl)
        r = xspec.score_realisation(c, t, p, A, save=save, profiles=P, run_fn=run_fn,
                                    kernel=kern, band=band, frame_s=frame_s,
                                    segment=segment, hrf=hrf)
        v = held_out_score(t, r["frames"], val, yv)
        scores[n] = v
        print(f"    {n:5d} iterations: held-out realised {v:+.4f}  "
              f"(rank {r['rank']:.1f})", flush=True)
    best = max(scores.values())
    best_n = min(n for n in cands if scores[n] >= best - a.select_tol)
    note = "" if scores[best_n] == best else (
        f" (cheapest within {a.select_tol} of {max(scores, key=scores.get)}, "
        f"which scored {best:+.4f})")
    print(f"  -> stopping at {best_n} iterations{note}")
    if best_n == cands[-1]:
        print(f"     WARNING: that is the top of the grid, so the peak may lie beyond it")
    return best_n


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", type=int, default=1120, help="realisation length")
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--iters", type=int, default=150, help="solver iterations")
    ap.add_argument("--rank-iters", type=int, default=0, dest="rank_iters",
                    help="fixed-point iterations matching the model's edge distribution")
    ap.add_argument("--nfreq", type=int, default=NFREQ)
    ap.add_argument("--pad", type=int, default=PAD)
    ap.add_argument("--nvert", type=int, default=NVERT)
    ap.add_argument("--select-iters", default="", dest="select_iters",
                    help="comma-separated iteration counts to choose between, by "
                         "REALISED score on held-out vertices (e.g. 10,25,50,100,200). "
                         "The stopping point is a hidden regularisation parameter whose "
                         "best value differs per configuration, and neither the solve "
                         "objective nor a held-out covariance match locates it.")
    ap.add_argument("--select-frames", type=int, default=1120, dest="select_frames",
                    help="realisation length used for selection only")
    ap.add_argument("--select-tol", type=float, default=0.005, dest="select_tol",
                    help="take the CHEAPEST candidate within this of the best, rather "
                         "than the argmax: selection uses one short draw, so differences "
                         "this size are noise, and paying 4x the solve for them is waste")
    ap.add_argument("--val-vert", type=int, default=1000, dest="val_vert",
                    help="held-out vertices for early stopping (0 = fixed iteration "
                         "count, which is a hidden regularisation parameter)")
    ap.add_argument("--whiten", type=float, default=0.0,
                    help="change of variables conditioning the solve (try 1e-3); "
                         "0 = off. See xspec.whiten")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1),
                    help="processes for the impulse responses and for the extra draws; "
                         "both are independent per piece / per draw, so this is near-"
                         "linear. 1 (or 0) = serial. Impulses that hit the cache never "
                         "reach the pool, so the default costs nothing on a rerun")
    ap.add_argument("--damp", type=float, default=None,
                    help="override interior damping per step (BEST_X carries 6.2e-04)")
    ap.add_argument("--impulse-frames", type=int, default=280, dest="impulse_frames",
                    help="impulse window; must exceed the field's decay time, which is "
                         "1/(damping per step). At 6.2e-04 that is ~49 frames; lower "
                         "damping rings longer and needs a longer window")
    ap.add_argument("--split", type=int, default=50,
                    help="pieces to divide the driven parcels into (sets the piece area)")
    ap.add_argument("--regions", default="sensory",
                    choices=("sensory", "dmn", "sensory+dmn", "spread",
                             "subcortical", "subcortical+sensory", "ascending",
                             "hybrid"),
                    help="which parcels are driven; 'spread' is an even whole-cortex "
                         "sample matched to the sensory driven area; 'ascending' drives "
                         "tractography-defined thalamic nucleus projection fields")
    ap.add_argument("--coupling", type=float, default=0.0,
                    help="long-range structural coupling strength (0 = off); "
                         "dimensionless, see connectome.load_enigma")
    ap.add_argument("--coupling-mm", type=float, default=60.0, dest="coupling_mm",
                    help="shortest connection counted as long-range")
    ap.add_argument("--coupling-keep", type=float, default=0.15, dest="coupling_keep",
                    help="fraction of long connections kept, by distance residual")
    ap.add_argument("--coupling-lag", type=int, default=0, dest="coupling_lag",
                    help="uniform delay on the long-range term, in STEPS. Delaying a "
                         "linear term keeps the system LTI, so the convex solve is "
                         "unchanged and only H moves. One model step is ~0.2 ms by the "
                         "units.py calibration, so a physiological 10-30 ms delay is "
                         "only 50-150 steps")
    ap.add_argument("--coupling-surrogate", type=int, default=None, metavar="SEED",
                    dest="coupling_surrogate",
                    help="rewire the connectome preserving degree and edge-length "
                         "distribution: the control that separates 'this topology helps' "
                         "from 'any long-range redistribution helps'")
    ap.add_argument("--coupling-raw", action="store_true", dest="coupling_raw",
                    help="use the whole normalised connectome instead of the "
                         "distance-residual long-range filter")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="temporal FWHM in frames of the filter between field and "
                         "observable (0 = none); units.py says the model frame is "
                         "~1/100 of a TR, so this is where that gap would be closed")
    ap.add_argument("--regimes", type=int, default=1,
                    help="media switched within the run (1 = the single-medium path)")
    ap.add_argument("--epoch", type=int, default=regimes.EPOCH_FRAMES,
                    help="frames per regime epoch; must exceed the field's decay time")
    ap.add_argument("--regime-span", type=float, default=0.30, dest="regime_span",
                    help="spread of the per-regime map coefficient, in ln units")
    ap.add_argument("--regime-map", default="sulc", dest="regime_map",
                    choices=("myelin", "thickness", "sulc"),
                    help="which cortical map the regimes vary along")
    ap.add_argument("--regime-target", default="speed", dest="regime_target",
                    choices=("speed", "damp"), help="whether that map grades speed or damping")
    ap.add_argument("--share-input", action="store_true", dest="share_input",
                    help="constrain every regime to the same input cross-spectrum")
    ap.add_argument("--spread-scale", type=float, default=1.0, dest="spread_scale",
                    help="multiply the 'spread' area budget (1.0 = the sensory area)")
    ap.add_argument("--ascending-coverage", type=float, default=0.085,
                    dest="ascending_coverage",
                    help="driven-area fraction for --regions ascending when "
                         "--ascending-tau is 0 (0.085 ~= the incumbent driven area)")
    ap.add_argument("--hybrid-file", default="", dest="hybrid_file",
                    help="npz with `labels` (per-vertex piece index, -1 undriven) and "
                         "`tags`, for --regions hybrid. The pieces are built outside the "
                         "solve - Glasser parcels pick the driven territory, CsurfMaps1 "
                         "areas cut it up - so best_fit only has to read them and make "
                         "the usual taper profiles")
    ap.add_argument("--ascending-tau", type=float, default=0.0, dest="ascending_tau",
                    help="explicit density threshold; 0 = pick it from --ascending-coverage")
    ap.add_argument("--ascending-modes", type=int, default=80, dest="ascending_modes",
                    help="channel budget for the modal decomposition")
    ap.add_argument("--ascending-kmax", type=int, default=4, dest="ascending_kmax",
                    help="max Laplace modes per nucleus (the per-nucleus cap)")
    ap.add_argument("--centre", default="double", choices=("double", "none"),
                    help="'double' centres the target AND the model the same way; "
                         "'none' is the old behaviour, a pre-centred target scored "
                         "against an un-centred model")
    ap.add_argument("--target", default="normal",
                    choices=("normal", "raw"), help="what the solve matches")
    ap.add_argument("--oversample", type=int, default=0, metavar="K",
                    help="put the model on the fMRI clock with frames at TR/K, so it is "
                         "sampled faster than BOLD. Sets save and per-step damping "
                         "together so spread in mm/s and decay in seconds are unchanged, "
                         "and sizes the impulse window to the resulting decay. See "
                         "timescale.py for why the previous anchor put the whole model "
                         "above the resting-state band")
    ap.add_argument("--decay-s", type=float, default=None, dest="decay_s",
                    help="field decay time in SECONDS (default: the measured BOLD 1/e "
                         "time, 9.03 s). Pass 0 to carry the unanchored medium's 97.7 s")
    ap.add_argument("--spread-mm-s", type=float, default=None, dest="spread_mm_s",
                    help="wave spread in mm/s; sets `save`. With the decay pinned by the "
                         "data this is the one free parameter, and reach = spread x decay")
    ap.add_argument("--seconds", type=float, default=577.0,
                    help="realisation length in SECONDS when --oversample is used "
                         "(577 s = the 895-TR NKI run)")
    ap.add_argument("--band", default="",
                    help="restrict the input cross-spectrum to LO,HI in Hz "
                         "(e.g. 0.01,0.1). Needs --oversample to have a clock")
    ap.add_argument("--fc-split", type=int, default=0, dest="fc_split",
                    help="weight the mesh edges by FC-profile similarity when bisecting "
                         "pieces, using N common partners (try 2000). 0 = the geometric "
                         "split. Pieces stay contiguous and area-balanced either way; "
                         "only WHICH vertices end up together changes")
    ap.add_argument("--impulse-decays", type=float, default=3.0, dest="impulse_decays",
                    help="how many decay times the impulse window must hold. The default "
                         "of 3 is what every run before 2026-09-04 used and leaves 4.6%% "
                         "error in H across a 0.01-0.08 Hz passband; 7 converges. Left at "
                         "3 so recorded runs still reproduce - raise it explicitly")
    ap.add_argument("--bandpass", default="",
                    help="passband the TARGET was filtered to, LO,HI in Hz (e.g. "
                         "0.01,0.08 for any RBC/XCP-D target). Multiplies H by the "
                         "filter's |H|^2 and applies the same filter to the realised "
                         "frames, so the model is solved and scored on what survives "
                         "the filter instead of on power the target cannot contain. "
                         "Needs --oversample for a clock. Distinct from --band, which "
                         "restricts where the INPUT may put power rather than what the "
                         "observable keeps")
    ap.add_argument("--match-spectrum", action="store_true", dest="match_spectrum",
                    help="hold the model's OUTPUT power spectrum to the measured BOLD "
                         "spectrum (data/cache/bold_psd.npz). Convex, and a much tighter "
                         "statement than a band: the empirical spectrum falls as f^-2.6 "
                         "with 84%% of its variance in 0.01-0.1 Hz. Needs --oversample")
    ap.add_argument("--hrf", action="store_true",
                    help="observe the field through the canonical haemodynamic response "
                         "(core/hrf.py), on both sides: H is multiplied by its gain on the "
                         "solved bins and the realised frames are convolved with the same "
                         "kernel. Without it the observable keeps power up to the fMRI "
                         "Nyquist that BOLD does not have. Needs --oversample for a clock")
    ap.add_argument("--inertial-s", type=float, default=None, dest="inertial_s",
                    help="rotation as an inertial period 2 pi / f in SECONDS ('inf' = no "
                         "rotation). Default: BEST_X's 1.1e-5 per integration step, which "
                         "is a different period at every steps-per-frame. Needs --oversample")
    ap.add_argument("--edge-s", type=float, default=None, dest="edge_s",
                    help="absorption at the rim of the sheet (the medial-wall cut), as the "
                         "time constant 1/rate in SECONDS at the rim itself ('inf' = none); "
                         "it ramps to zero over SPONGE_WIDTH_FIXED mm. Default: BEST_X's "
                         "1.8e-3 per integration step. Needs --oversample")
    ap.add_argument("--bold-smooth", action="store_true", dest="bold_smooth",
                    help="low-pass the field to the fMRI Nyquist before scoring, with "
                         "the same kernel folded into the transfer function")
    ap.add_argument("--profile", default="taper", choices=("taper", "gauss"),
                    help="driven-region shape. 'taper' is the smoothstep whose width is "
                         "set by the piece's own size; 'gauss' is a fixed-width kernel in "
                         "mm, so piece count controls channels only")
    ap.add_argument("--profile-fwhm", type=float, default=10.0, dest="profile_fwhm",
                    help="FWHM in mm for --profile gauss")
    ap.add_argument("--profile-mask", action="store_true", dest="profile_mask",
                    help="restrict gaussian profiles to the driven parcels, so the "
                         "driven AREA matches the taper version and only the shape "
                         "differs. Without it a wide kernel drives far more cortex and "
                         "coverage is confounded with profile shape")
    ap.add_argument("--smooth-fwhm", type=float, default=0.0, dest="smooth_fwhm",
                    help="spatially smooth the observable by this FWHM, mm, geodesic on the "
                         "midthickness (surface_smooth), as the target's preprocessing did - "
                         "6 for any RBC/XCP-D target. Linear, so it is folded into H: each "
                         "solve vertex's row becomes the kernel-weighted sum of the rows it "
                         "touches. Applied to the realised frames the same way")
    ap.add_argument("--fit-bands", default="", dest="fit_bands",
                    help="fit FC WITHIN frequency bands instead of the whole spectrum: "
                         "comma-separated LO-HI in Hz (or 'all' for the unfiltered FC as a "
                         "term of its own), each matched to its own band FC from "
                         "--band-dir (targets/rbc_nobp.py --build-bands), equally weighted. "
                         "Factor solver only")
    ap.add_argument("--band-dir", default="results/fc/nobp/bands", dest="band_dir")
    ap.add_argument("--fc-path", default="", dest="fc_path",
                    help="pin the target FC matrix instead of taking the newest one "
                         "matching fc_score's glob. Needed for anything in results/fc/"
                         "task, which is deliberately outside that glob")
    ap.add_argument("--medoid-from", default="", dest="medoid_from",
                    help="take the solve and validation vertex subsets from THIS target "
                         "rather than from the one being fitted. Two arms whose solved "
                         "inputs are to be differenced have to have been solved on the "
                         "same vertices; xspec.medoid_subset keys its cache on the "
                         "vertex COUNT alone, so same-sized targets would otherwise "
                         "share a subset by accident rather than by intent")
    ap.add_argument("--segment-s", type=float, default=0.0, dest="segment_s",
                    help="the target was estimated from demeaned blocks this many "
                         "seconds long (18.1 for the checkerboard's 28-frame windows). "
                         "Multiplies H by bandpass.segment_response and chops the "
                         "realised frames the same way, so both sides lose the same low "
                         "frequencies. Needs --oversample for a clock, like --bandpass")
    ap.add_argument("--score-affinity", action="store_true", dest="score_affinity",
                    help="also score in affinity space, where the ceiling is 1 rather "
                         "than the 0.866 a raw-FC score imposes on an affinity fit. Both "
                         "numbers are reported; they are different metrics and the "
                         "affinity one is NOT comparable to a raw-FC sim")
    ap.add_argument("--target-affinity", type=int, default=0, dest="target_affinity",
                    help="fit a rank-K reconstruction of the FC's cosine affinity instead "
                         "of the FC. Scoring is untouched, so the run is still measured "
                         "against the raw target and the number stays comparable")
    ap.add_argument("--affinity-thresh", type=float, default=0.90, dest="affinity_thresh")
    ap.add_argument("--map-search", default="", dest="map_search",
                    help="results/mapsearch_<tag>.npz from fit/map_search.py: takes the "
                         "map basis and the searched speed/damping coefficients from it. "
                         "The search ran against a REDUCED solve (400 vertices, 50 "
                         "iterations) that preserves rank and not spacing, so its gain "
                         "does not transfer and the medium has to be scored here")
    ap.add_argument("--maps-scale", type=float, default=1.0, dest="maps_scale",
                    help="scale the six speed/damping map coefficients in BEST_X. 0 is a "
                         "medium with no cortical grading at all, 1 the incumbent, and "
                         "1.28 puts the largest coefficient on COEF_LIM. Those "
                         "coefficients are the bo_step winner and predate the clock "
                         "retune, the RBC target and the passband, so what they "
                         "contribute under the current objective is unmeasured")
    ap.add_argument("--solver", default="gradient", choices=("gradient", "factor"),
                    help="'gradient' is the incumbent projected-gradient walk on the PSD "
                         "cone, stopping on --iters. 'factor' writes S = L L^H and runs "
                         "L-BFGS on L to convergence, so the stopping point is a "
                         "tolerance rather than a step count and the rank is declared")
    ap.add_argument("--rank", type=int, default=8,
                    help="rank of L for --solver factor")
    ap.add_argument("--factor-seed", type=int, default=0, dest="factor_seed",
                    help="seed of the random starting L for --solver factor. Every solve "
                         "before this option started from seed 0")
    ap.add_argument("--maxfun", type=int, default=20000,
                    help="evaluation budget for --solver factor")
    ap.add_argument("--prank-mu", type=float, default=0.0, dest="prank_mu",
                    help="weight on xspec.prank_ratio DURING the --solver factor solve, in "
                         "the same units as the fit it is added to: the objective becomes "
                         "rho + mu * PR(sum_f w_f S_f)/K, so mu is what one unit of "
                         "normalised participation ratio is worth in Spearman. The "
                         "realisability term --maxfun has been standing in for; unlike "
                         "prank_reg through family_member it shapes the whole path rather "
                         "than walking back from the argmax")
    ap.add_argument("--shells", type=int, default=1,
                    help="split each piece into this many concentric shells by erosion "
                         "depth, so the solve chooses the drive's RADIAL shape instead of "
                         "only its amplitude. 1 reproduces taper_profiles exactly. Needs "
                         "radial room: pieces are 2-4 rings deep at --split 40 and 2-6 "
                         "at --split 1, and a shell count past the ring count collapses "
                         "back to one-hot")
    ap.add_argument("--decimate", default="snapshot", choices=("snapshot", "mean"),
                    help="how steps become frames: 'snapshot' keeps the last step (the "
                         "original; folds content above the frame Nyquist), 'mean' averages "
                         "over the frame's steps. Applies to the impulse responses and to "
                         "every realisation alike; see fluid.run")
    ap.add_argument("--map-coefs", default="", dest="map_coefs",
                    help="a designed grading in place of BEST_X's six map coefficients: "
                         "comma-separated role:map=value, role speed or damping, map one "
                         "of fluid.MAPS_DEFAULT, value in ln units per map sd (e.g. "
                         "'speed:myelin=0.15'). Every coefficient not named is 0")
    ap.add_argument("--maps-median-match", action="store_true", dest="maps_median_match",
                    help="rescale steps per frame and base damping so the map-graded medium's "
                         "MEDIAN speed and decay equal the flat medium's at the same "
                         "--spread-mm-s/--decay-s, leaving only the regional grading")
    ap.add_argument("--map-clip", default="none", dest="map_clip",
                    choices=("none", "iqr", "tukey", "sd2"),
                    help="clip the z-scored cortical maps' tails before grading the "
                         "medium, then restandardise (see cortical_maps.clip_maps). The "
                         "maps are statistical, exp(a.M) is exponential in them and H = "
                         "c^2 squares it, so a handful of tail vertices set the whole "
                         "dynamic range: unclipped the incumbent spans 33x in depth, "
                         "'iqr' 5.9x. Clipping acts on the MAP, so the gradient across "
                         "the bulk of cortex is untouched; shrinking `a` instead would "
                         "flatten everywhere to control the tail. Default none, which "
                         "reproduces every earlier run")
    ap.add_argument("--lag-taus", default="", dest="lag_taus",
                    help="comma-separated lags in TR (e.g. 1,3,5). Adds the ANTISYMMETRIC "
                         "part of the lagged covariances to the solve objective, via "
                         "xspec.solve_lagged. Zero-lag FC is a second moment and cannot "
                         "see lead-lag at all: at tau=0 the sine in Phi(tau) vanishes, so "
                         "Im(M_f) - the model cross-spectrum's phase - is unconstrained "
                         "by it. The antisymmetric blocks are orthogonal to the symmetric "
                         "part by construction, so this adds information instead of "
                         "reweighting what the zero-lag objective already matches. Needs "
                         "--oversample for a clock, like --bandpass")
    ap.add_argument("--wa", type=float, default=1.0,
                    help="weight on the antisymmetric block against the zero-lag block "
                         "in --lag-taus. Both blocks are normalised jointly, so this is "
                         "a ratio and not a scale")
    ap.add_argument("--lag-gsr", action="store_true", dest="lag_gsr",
                    help="take the lagged target from the GSR'd RBC scans. Default is "
                         "raw, matching fit/torch_fit.py. Note this is a DIFFERENT target, "
                         "not a different weighting of the same one")
    ap.add_argument("--tag", default="best")
    ap.add_argument("--best", action="store_true",
                    help="the pinned best sensory-only configuration (see BEST). Any "
                         "flag given explicitly still wins, so this is a starting point "
                         "rather than a lock")
    a = ap.parse_args()
    if a.lag_taus:
        # Every one of these routes the solve through xspec.solve, which has no lagged
        # block. Failing here is the alternative to silently solving the zero-lag
        # objective and labelling the result as lagged.
        if not a.oversample:
            raise SystemExit("  --lag-taus needs --oversample: the lags are given in TR "
                             "and become model frames only once there is a clock")
        bad = [nm for nm, hit in (("--solver factor", a.solver == "factor"),
                                  ("--select-iters", bool(a.select_iters)),
                                  ("--rank-iters", a.rank_iters > 0),
                                  ("--whiten", a.whiten > 0),
                                  ("--regimes > 1", a.regimes > 1),
                                  ("--share-input", a.share_input)) if hit]
        if bad:
            raise SystemExit(f"  --lag-taus does not go through {', '.join(bad)}: that "
                             f"path calls xspec.solve, which has no lagged block")

    if a.best:
        # only fill in what the caller did not ask for, so --best --damp 1e-4 means what
        # it looks like it means
        given = set(sys.argv[1:])
        for k, v in BEST.items():
            if "--" + k.replace("_", "-") not in given:
                setattr(a, k, v)
        print("  --best: " + ", ".join(f"{k}={getattr(a, k)}" for k in BEST))

    c = load_cortex("fsaverage5", verbose=False)
    t = (fc_score.FCTarget(c, fc_path=a.fc_path, centre=a.centre, verbose=True)
         if a.fc_path else fc_score.default_target(c, centre=a.centre, verbose=True))
    mm = MoranMatch(c, t)
    if a.score_affinity:
        t.attach_affinity(a.affinity_thresh)
        print(f"  scoring in affinity space as well (row threshold "
              f"{a.affinity_thresh:g}); the two numbers are different metrics")
    if a.regions == "hybrid":
        if not a.hybrid_file:
            raise SystemExit("  --regions hybrid needs --hybrid-file")
        z = np.load(a.hybrid_file, allow_pickle=True)
        labels = np.asarray(z["labels"], np.int64)
        tags = [str(v) for v in np.asarray(z["tags"])]
        if labels.shape[0] != c.nV:
            raise SystemExit(f"  {a.hybrid_file} has {labels.shape[0]} labels for "
                             f"{c.nV} vertices")
        if "profiles" in z.files:
            # the basis carries its own profiles - signed eigenmodes, say, which no
            # labelling can express. --profile is then not applicable and is ignored.
            P = np.asarray(z["profiles"], np.float32)
            if P.shape != (len(tags), c.nV):
                raise SystemExit(f"  profiles {P.shape} for {len(tags)} tags x {c.nV}")
            print(f"  profiles read from the file ({P.shape[0]} channels); "
                  f"--profile {a.profile} not applied")
        elif a.profile == "taper":
            P = subparcels.taper_profiles(c, labels, len(tags))
        else:
            P = subparcels.gauss_profiles(c, labels, len(tags), a.profile_fwhm,
                                          mask=(labels >= 0) if a.profile_mask else None)
        drv = float(np.asarray(c.A, float)[labels >= 0].sum())
        print(f"  hybrid input: {len(tags)} channels, "
              f"{int((labels >= 0).sum())} driven vertices, {drv:.0f} mm2 "
              f"({100 * drv / float(np.asarray(c.A, float)[np.asarray(c.lab) > 0].sum()):.1f}% "
              f"of cortex), from {os.path.basename(a.hybrid_file)}")
    elif a.regions == "ascending":
        import ascending
        names, fields = ascending.load_fields(c)
        tau = (a.ascending_tau if a.ascending_tau > 0
               else ascending.tau_for_coverage(c, names, fields,
                                               a.ascending_coverage))
        P, tags, frac, meta = ascending.modal_channels(
            c, names, fields, tau, a.ascending_modes, k_max=a.ascending_kmax)
        labels = np.full(c.nV, -1, np.int64)
        print(f"  ascending input: {len(tags)} channels from {len(names)} nuclei, "
              f"tau {tau:g}, coverage {frac[0]:.2%} ({frac[1]:.0f} mm2)")
    else:
        parcels, split = subparcels.region_set(c, a.regions, a.split, a.spread_scale)
        fc_split = None
        if a.fc_split:
            fc_split = subparcels.fc_profiles(c, t, npart=a.fc_split)
            print(f"  splitting pieces by FC profile ({a.fc_split} common partners) rather "
                  f"than by mesh geometry alone")
        labels, tags = subparcels.split_parcels(
            c, parcels, split, verbose=False, fc=fc_split,
            fc_key=f"_fc{a.fc_split}" if a.fc_split else "")
        if a.profile == "taper":
            P = subparcels.shell_profiles(c, labels, len(tags), a.shells)
            if a.shells > 1:
                tags = [f"{t}s{j}" for t in tags for j in range(a.shells)]
                print(f"  {a.shells} concentric shells per piece: {len(P)} channels over the "
                      f"same {len(labels[labels >= 0])} driven vertices. The shells of a piece "
                      f"sum to the profile --shells 1 would have given it")
        else:
            P = subparcels.gauss_profiles(c, labels, len(tags), a.profile_fwhm,
                                          mask=(labels >= 0) if a.profile_mask else None)
    x = BEST_X.copy()
    clock = None
    if a.oversample:
        import timescale
        clock = timescale.plan(a.oversample,
                               decay_s=(None if a.decay_s == 0 else
                                        (a.decay_s or timescale.BOLD_TAU_S)),
                               spread_mm_s=a.spread_mm_s)
        x[3] = np.log10(clock["save"])
        x[0] = np.log10(clock["damp"])
        # The window has to hold the decay, which at a finer `save` is many more FRAMES
        # even though it is the same number of seconds.
        #
        # 3 decay times is not enough once the observable is bandpassed. Cutting there
        # leaves the response at exp(-3) = 5% of peak, and the truncation shows up as
        # 4.6% mean error in H across 0.01-0.08 Hz - measured on the decay-25 medium
        # against a 13-decay-time reference. Under a broadband objective that error was
        # spread over every frequency; the passband IS the low-frequency end, so it now
        # lands on exactly what is being fitted. 6-7 decay times converges: at 6.6 the
        # same comparison gives 0.18%.
        #
        # A second constraint applies with --bandpass: a window shorter than one cycle of
        # the lowest passband frequency cannot represent it. At decay 12 s the 3x rule
        # gave 36 s against a 100 s cycle at 0.01 Hz.
        decay_fr = 1.0 / (clock["damp"] * clock["save"])
        need = a.impulse_decays * decay_fr
        if a.bandpass:
            need = max(need, 1.0 / (float(a.bandpass.split(",")[0]) * clock["frame_s"]))
        if a.impulse_frames < need:
            a.impulse_frames = int(np.ceil(need / 64.0) * 64)
        if a.pad < a.impulse_frames:
            a.pad = int(2 ** np.ceil(np.log2(a.impulse_frames)))
        a.frames = timescale.frames_for(a.seconds, clock["frame_s"])
        if a.bold_smooth:
            a.smooth = timescale.bold_fwhm_frames(clock["frame_s"])
        print(f"  clock: frame {clock['frame_s']:.4f}s, impulse window "
              f"{a.impulse_frames} frames ({a.impulse_frames*clock['frame_s']:.0f}s, "
              f"decay {decay_fr:.0f} frames), pad {a.pad}, realise {a.frames} frames "
              f"({a.seconds:.0f}s)")
    if a.map_coefs:
        import fluid as _fl
        if a.maps_scale != 1.0:
            raise SystemExit("  --map-coefs sets the coefficients itself; leave --maps-scale at 1")
        x[4:10] = 0.0
        for item in a.map_coefs.split(","):
            role, rest = item.split(":")
            name, val = rest.split("=")
            if role not in ("speed", "damping") or name not in _fl.MAPS_DEFAULT:
                raise SystemExit(f"  --map-coefs: {item!r} is not speed|damping:"
                                 f"{'|'.join(_fl.MAPS_DEFAULT)}=value")
            v = float(val)
            if abs(v) > _fl.COEF_LIM:
                raise SystemExit(f"  --map-coefs: {v} is outside COEF_LIM {_fl.COEF_LIM}")
            x[(4 if role == "speed" else 7) + list(_fl.MAPS_DEFAULT).index(name)] = v
        print(f"  designed grading {a.map_coefs}: a {np.round(x[4:7], 3)}, "
              f"b {np.round(x[7:10], 3)} (maps {', '.join(_fl.MAPS_DEFAULT)})")
    if a.maps_scale != 1.0:
        import fluid as _fl
        x[4:10] = x[4:10] * a.maps_scale
        print(f"  map coefficients scaled by {a.maps_scale:g}: "
              f"a {np.round(x[4:7], 3)}, b {np.round(x[7:10], 3)} "
              f"(COEF_LIM {_fl.COEF_LIM})")
    if a.damp is not None:
        x[0] = np.log10(a.damp)
    if a.maps_median_match and a.maps_scale != 0:
        # The maps change the OVERALL medium as well as grading it: dt is CFL-locked to the
        # fastest vertex, so a graded medium travels less per step at its median than the flat
        # one does, and exp(b.M) moves the median damping. Rescale the clock - steps per frame
        # and the base per-step damping - so the MEDIAN vertex travels and decays per second
        # as the flat medium of the same --spread-mm-s/--decay-s would. Then the regional
        # grading is the only difference from that flat medium.
        import fluid as _fl
        xf = np.array(x, float); xf[4:10] = 0.0
        pf, save_f, _ = bo_step.unpack(xf, c)
        pm, _, _ = bo_step.unpack(x, c); pm["map_clip"] = a.map_clip
        dt_f = _fl.build(c, pf)[1]
        cm, sgm = _fl.fields(c, pm)
        dt_m = _fl.build(c, pm)[1]
        r_c = float(np.median(cm) * dt_m / dt_f)            # median distance per step, ratio
        m_s = float(np.median(sgm) * dt_m / 10 ** x[0])     # median damping multiplier
        save_m = int(round(save_f / r_c))
        d_m = 10 ** x[0] * save_f / (save_m * m_s)
        print(f"  maps median-matched: median speed per step x{r_c:.3f} and damping x{m_s:.3f} "
              f"of the flat medium's; save {save_f} -> {save_m} steps/frame, base damping "
              f"{10**x[0]:.3e} -> {d_m:.3e} per step (median speed off by "
              f"{save_m * r_c / save_f - 1:+.1%} from rounding)", flush=True)
        x[3], x[0] = np.log10(save_m), np.log10(d_m)
    if a.inertial_s is not None or a.edge_s is not None:
        # x holds both per integration step; one step is frame_s / save seconds
        if clock is None:
            raise SystemExit("  --inertial-s and --edge-s are in seconds and need "
                             "--oversample for a clock")
        step_s = clock["frame_s"] / 10.0 ** x[3]
        if a.inertial_s is not None:
            x[1] = (-12.0 if not np.isfinite(a.inertial_s) else
                    np.log10(2.0 * np.pi / a.inertial_s * step_s))
        if a.edge_s is not None:
            x[2] = -12.0 if not np.isfinite(a.edge_s) else np.log10(step_s / a.edge_s)
    p, save, _ = bo_step.unpack(x, c)
    p["map_clip"] = a.map_clip
    p["decimate"] = a.decimate
    if a.decimate != "snapshot":
        print(f"  frames are the {a.decimate} of the field over each frame's {save} steps, "
              f"not a snapshot (anti-alias; impulses and realisation alike)")
    if a.map_clip != "none":
        _cf, _sg = bo_step.fl.fields(c, p)
        _H = _cf ** 2
        print(f"  maps clipped ({a.map_clip}): speed {_cf.min():.3f}-{_cf.max():.3f} "
              f"({_cf.max()/_cf.min():.1f}x), depth {_H.min():.3f}-{_H.max():.3f} "
              f"({_H.max()/_H.min():.1f}x), damping {_sg.min():.5f}-{_sg.max():.5f} "
              f"({_sg.max()/_sg.min():.1f}x)")
    ms = None
    if a.map_search:
        ms = np.load(a.map_search, allow_pickle=True)
        mp = tuple(str(v) for v in ms["maps"])
        bx = np.asarray(ms["best_x"], float)
        p = dict(p); p["maps"] = mp
        p["a"], p["b"] = bx[:len(mp)], bx[len(mp):]
        import fluid as _fl
        cf, sg = _fl.map_fields(c, p)
        print(f"  medium from {os.path.basename(a.map_search)}: {len(mp)} maps "
              f"({', '.join(mp)})")
        print(f"    surrogate rho {float(ms['best']):+.6f} against incumbent "
              f"{float(ms['r0']):+.6f} ({float(ms['best'])-float(ms['r0']):+.6f}) "
              f"over {int(ms['n'])} candidates")
        print(f"    speed {cf.min():.3f}-{cf.max():.3f} ({cf.max()/cf.min():.1f}x), "
              f"damping {sg.min():.2e}-{sg.max():.2e} ({sg.max()/sg.min():.1f}x)")
    if clock is not None:
        # the same two numbers in seconds, and against the bulk decay, so they can be
        # compared across media whose steps per frame differ
        step_s = clock["frame_s"] / save
        f_s, rim_s = 10 ** x[1] / step_s, 10 ** x[2] / step_s
        dec_s = step_s / 10 ** x[0]
        print(f"  rotation: inertial period {2 * np.pi / f_s:.4g} s ({f_s * dec_s:.2g} rad "
              f"per decay time), Rossby radius {p['Ld']:.4g} mm; edge absorption at the rim: "
              f"time {1 / rim_s:.4g} s ({rim_s * dec_s:.2g}x the bulk damping rate)")
    print(f"  {len(P)} pieces, save {save} steps/frame, per-step damping "
          f"{10**x[0]:.2e}, rotation {10**x[1]:.2e}, sponge {10**x[2]:.2e}"
          + (f", impulse window {a.impulse_frames} frames "
             f"(decay {1.0/(10**x[0]*save):.0f})" if a.impulse_frames != 280 else ""))

    seg_fr = 0
    if a.segment_s:
        if clock is None:
            raise SystemExit("  --segment-s needs --oversample: the window is defined in "
                             "seconds and without a clock there is no mapping to frames")
        seg_fr = int(round(a.segment_s / clock["frame_s"]))
        print(f"  target estimated from {a.segment_s:g}s demeaned blocks "
              f"= {seg_fr} model frames")

    bp = fs_bp = None
    if a.bandpass:
        if clock is None:
            raise SystemExit("  --bandpass needs --oversample: the filter is defined in "
                             "Hz and without a clock there is no mapping from frames")
        bp = tuple(float(v) for v in a.bandpass.split(","))
        if len(bp) != 2:
            raise SystemExit("  --bandpass takes LO,HI in Hz")
        fs_bp = clock["frame_s"]
        print(f"  observable bandpassed {bp[0]}-{bp[1]} Hz, matching the target's filter")
    if a.hrf:
        if clock is None:
            raise SystemExit("  --hrf needs --oversample: the kernel is defined in seconds "
                             "and without a clock there is no mapping to frames")
        fs_bp = clock["frame_s"]           # the frame clock both filters are defined on
        print("  observable seen through the canonical HRF (core/hrf.py)")

    tm, mkey = t, None
    if a.medoid_from:
        tm = fc_score.FCTarget(c, fc_path=a.medoid_from, centre=a.centre, verbose=False)
        if not np.array_equal(tm.vertices, t.vertices):
            raise SystemExit("  --medoid-from is on different vertices from the target; "
                             "the subsets would index different things")
        mkey = os.path.basename(a.medoid_from).split("_hemi")[0]
        print(f"  solve vertices taken from {mkey}")
    sub = xspec.medoid_subset(tm, a.nvert, cache_key=mkey)
    # held-out vertices serve two mechanisms that must not both run: selecting the
    # stopping point by realised score (--select-iters), or early stopping inside the
    # solve on the predicted covariance. Selection supersedes it, so it wins.
    n_val = a.val_vert or (1000 if a.select_iters else 0)
    val = xspec.validation_subset(tm, sub, n_val) if n_val else None
    n = len(sub)
    iu = np.triu_indices(n, 1)
    raw = np.asarray(t.target_fc()[np.ix_(sub, sub)], np.float64)
    raw = raw - raw.mean(0, keepdims=True) - raw.mean(1, keepdims=True) + raw.mean()

    t0 = time.time()
    kern = units.smoothing_kernel(a.smooth) if a.smooth > 0 else None
    cpl = None
    if a.coupling > 0:
        import connectome
        D180 = connectome.parcel_distances(c, verbose=False)
        Wr = connectome.load_enigma(c)
        if not a.coupling_raw:
            Wr = connectome.residual_W(Wr, D180, a.coupling_keep, a.coupling_mm)
        if a.coupling_surrogate is not None:
            Wr = connectome.surrogate_W(Wr, D180, seed=a.coupling_surrogate)
        cpl = connectome.CouplingOperator(c, Wr, a.coupling, a.coupling_lag)
        # The impulse window has to hold the delayed arrival AND the decay that follows
        # it, or the response is truncated and H describes a system nobody simulates -
        # the identity the whole convex solve rests on.
        decay = 1.0 / (10 ** x[0] * save)                      # frames
        need = a.coupling_lag / save + 3.0 * decay
        if a.impulse_frames <= need:
            raise SystemExit(
                f"  impulse window {a.impulse_frames} frames is too short for lag "
                f"{a.coupling_lag} steps ({a.coupling_lag/save:.1f} frames) plus 3 decay "
                f"times ({3*decay:.0f} frames): need > {need:.0f}. Raise "
                f"--impulse-frames.")
        print(f"  coupling lam {a.coupling:g}, lag {a.coupling_lag} steps "
              f"({a.coupling_lag/save:.2f} frames)"
              + ("  [SURROGATE]" if a.coupling_surrogate is not None else "")
              + (", unfiltered W" if a.coupling_raw else "")
              + f": dt*bound {regimes.common_dt(c, [p]) * cpl.spectral_bound():.4g} "
              f"(needs << 1); window {a.impulse_frames} > {need:.0f} frames needed")
    nb = a.regimes
    if nb == 1:
        # `transfer` reads the solve vertices and the held-out ones and nothing else, so
        # only those columns are stored. The integration is untouched - every step still
        # evolves the whole sheet - and no number changes; what changes is that the array
        # is not carried at 9,374 columns when 1,000 are read, then padded to a power of
        # two with the original still live. The saving scales with the impulse window, so
        # it is small now and decisive for a faster medium, where a lower per-step damping
        # makes the response ring for ten times as many frames.
        cols_need = t.cols[sub] if val is None else np.concatenate([t.cols[sub],
                                                                    t.cols[val]])
        Ksm = None
        if a.smooth_fwhm > 0:
            # smoothing needs every vertex the kernels of the read vertices touch
            Kfull = surface_smooth.smoothing_matrix(c, a.smooth_fwhm)
            Kr = Kfull[np.asarray(cols_need, np.int64)]
            keep = np.unique(np.concatenate([np.asarray(cols_need, np.int64), Kr.indices]))
            Ksm = Kr[:, keep].tocsr()                 # (n read, n keep)
            sub_k = np.arange(len(sub))
            val_k = None if val is None else np.arange(len(sub), len(cols_need))
        else:
            keep, inv = np.unique(np.asarray(cols_need, np.int64), return_inverse=True)
            sub_k = inv[:len(sub)]                   # the same vertices, re-indexed
            val_k = None if val is None else inv[len(sub):]
        resp = xspec.impulse_responses(c, list(range(len(P))), p, a.impulse_frames * save, save,
                                       profiles=P, verbose=False, coupling=cpl,
                                       workers=a.workers, keep=keep)
        # transfer zero-pads to a.pad inside its FFT, in blocks of channels, so the padded
        # copy is never formed - at 1,880 channels x 2,000 vertices it would be ~62 GB.
        npad = max(a.pad, resp.shape[1])
        print(f"  impulse responses over {len(keep)} of {c.nV} vertices "
              f"({resp.nbytes/2**30:.2f} GiB, {9374/max(len(keep),1):.1f}x smaller "
              f"than full width)")
        if Ksm is not None:
            Hk, w, idx = xspec.transfer(resp, np.arange(len(keep)), a.nfreq, kernel=kern,
                                        n=npad)
            Hs = np.stack([np.asarray(Ksm @ Hk[f]) for f in range(len(idx))]).astype(Hk.dtype)
            del Hk
            H = np.ascontiguousarray(Hs[:, sub_k])
            Hv = np.ascontiguousarray(Hs[:, val_k]) if val is not None else None
            del Hs
            print(f"  smoothed {a.smooth_fwhm:g} mm: H read from {len(keep)} vertices onto "
                  f"{len(cols_need)}", flush=True)
        else:
            H, w, idx = xspec.transfer(resp, sub_k, a.nfreq, kernel=kern, n=npad)
            Hv = (xspec.transfer(resp, val_k, a.nfreq, kernel=kern, n=npad)[0]
                  if val is not None else None)
        ref_frames, ps, dt = npad, None, None
        del resp                 # H and Hv are all that is wanted from it
        if bp is not None:
            # the filter is linear, so like the smoothing kernel it simply multiplies the
            # transfer function - the solve is unchanged and costs nothing extra
            import bandpass
            br = bandpass.transfer_response(idx, ref_frames, clock["frame_s"], *bp)
            H = H * br[:, None, None]
            if Hv is not None:
                Hv = Hv * br[:, None, None]
            print(f"    filter response over the kept bins: {br.min():.3f}-{br.max():.3f}, "
                  f"{int((br > 0.5).sum())} of {len(br)} bins above 0.5")
        if a.hrf:
            # a gain identical at every vertex, so like the passband it multiplies H; its
            # phase is a common delay that no cross-spectrum between vertices can see
            import hrf
            hr = hrf.transfer_response(idx, ref_frames, clock["frame_s"])
            H = H * hr[:, None, None]
            if Hv is not None:
                Hv = Hv * hr[:, None, None]
            fb = np.asarray(idx, float) / (ref_frames * clock["frame_s"])
            print(f"    HRF power over the kept bins: {hr.min()**2:.2e}-{hr.max()**2:.3f}, "
                  f"below 1% from {fb[np.flatnonzero(hr ** 2 < 0.01)[0]]:.3f} Hz"
                  if (hr ** 2 < 0.01).any() else
                  f"    HRF power over the kept bins: {hr.min()**2:.3f}-{hr.max()**2:.3f}")
        if seg_fr:
            import bandpass
            sr = bandpass.segment_response(idx, ref_frames, clock["frame_s"], seg_fr)
            H = H * sr[:, None, None]
            if Hv is not None:
                Hv = Hv * sr[:, None, None]
            fb = np.asarray(idx, float) / (ref_frames * clock["frame_s"])
            for hz in (0.01, 0.02, 0.03, 0.05):
                k = int(np.argmin(np.abs(fb - hz)))
                print(f"    segment weighting keeps {sr[k]**2:6.1%} of the power at "
                      f"{fb[k]:.4f} Hz")
    else:
        ps = regimes.regime_set(c, p, regime_deltas(
            nb, a.regime_span, a.regime_map, a.regime_target, base=p))
        dt = regimes.common_dt(c, ps)
        sched_f = regimes.schedule(a.frames, nb, a.epoch)
        occ = regimes.occupancy(sched_f, nb)
        dt1 = regimes.common_dt(c, [p])
        print(f"  {nb} regimes, epoch {a.epoch} frames, occupancy "
              f"{np.round(occ, 3)}, common dt {dt:.4g} (single medium {dt1:.4g})")
        H, w, idx, ref_frames = regimes.transfer_stack(
            c, ps, t.cols[sub], a.nfreq, a.pad, a.impulse_frames * save, save, P, occ, dt,
            kernel=kern)
        Hv = (regimes.transfer_stack(c, ps, t.cols[val], a.nfreq, a.pad,
                                     a.impulse_frames * save,
                                     save, P, occ, dt, verbose=False, kernel=kern)[0]
              if val is not None else None)
    print(f"  transfer: {H.shape[0]} frequencies x {H.shape[2]} channels from a "
          f"{ref_frames}-frame window [{time.time()-t0:.0f}s]")

    keep_f = None
    if a.band:
        if clock is None:
            raise SystemExit("  --band needs --oversample: without a clock there is no "
                             "mapping from frequency bins to Hz")
        import timescale
        lo, hi = (float(v) for v in a.band.split(","))
        keep_f = timescale.band_bins(idx, ref_frames, clock["frame_s"], (lo, hi))
        if not keep_f.any():
            raise SystemExit("  no solved frequency lies in that band")

    spec = None
    if a.match_spectrum:
        if clock is None:
            raise SystemExit("  --match-spectrum needs --oversample: without a clock "
                             "there is no mapping from frequency bins to Hz")
        import timescale
        spec = timescale.bold_power(idx, ref_frames, clock["frame_s"], w)
        if spec.sum() <= 0:
            raise SystemExit("  no solved frequency lies in the measured BOLD range")

    fit_src = raw
    if a.target_affinity:
        import gradients
        A = gradients.affinity_lowrank(t.target_fc(), a.target_affinity,
                                       thresh=a.affinity_thresh, sub=sub)
        A = A - A.mean(0, keepdims=True) - A.mean(1, keepdims=True) + A.mean()
        print(f"  fitting a rank-{a.target_affinity} affinity "
              f"(row threshold {a.affinity_thresh:g}) instead of the FC; it correlates "
              f"with the raw target at spearman "
              f"{__import__('scipy.stats', fromlist=['x']).spearmanr(A[iu], raw[iu]).statistic:+.4f}. "
              f"This changes only what the solve is handed; the metric is whatever "
              f"--score-affinity selects")
        fit_src = A
    Tgt = normal_scores(fit_src, iu) if a.target == "normal" else fit_src
    Lw = None
    if a.whiten > 0:
        H, Lw = xspec.whiten(H, a.whiten)
        if Hv is not None:
            Hv = np.stack([np.linalg.solve(Lw[f], Hv[f].conj().T).conj().T
                           for f in range(len(Lw))])
        print(f"  whitened solve (eps {a.whiten:g}): H^H H conditioned to "
              f"{np.linalg.cond(H[0].conj().T @ H[0]):.1f} at the first frequency")

    val_Ct = None if val is None else np.asarray(
        t.target_fc()[np.ix_(val, val)], np.float64)

    if a.select_iters:
        a.iters = select_iters(a, c, t, p, P, H, w, idx, ref_frames, save, val, val_Ct,
                               Tgt, nb, sched_f if nb > 1 else None,
                               ps if nb > 1 else None, dt if nb > 1 else None, kern, cpl,
                               Lw, keep_f, spec, band=bp, frame_s=fs_bp,
                               segment=seg_fr, hrf=a.hrf)
    tr = []
    s_fac = None                 # (factor, trace) when the solve is factored; see the save
    if a.lag_taus:
        import lagged as _lg
        taus = [int(v) for v in a.lag_taus.split(",") if v.strip()]
        # the target's own fsaverage5 indices for the solve vertices, which is the space
        # the cached RBC scans are in - the same construction fit/torch_fit.py uses, so
        # the two paths are fitted against the same lagged target rather than two
        # separately-derived ones
        fs5 = np.asarray(c.old)[np.asarray(t.cols)[sub]]
        E = _lg.empirical_rbc(taus, fs5, gsr=a.lag_gsr)
        # passed raw: solve_lagged double-centres and antisymmetrises A_tgt itself
        ph0 = _lg.phases(idx, ref_frames, [0] + [k * a.oversample for k in taus])
        print(f"  lagged objective: taus {taus} TR = "
              f"{[k * a.oversample for k in taus]} model frames, wa {a.wa:g}, "
              f"{'gsr' if a.lag_gsr else 'raw'} target")
        # verbose, unlike the zero-lag path. solve_lagged is the expensive one - a model
        # evaluation is H_f S_f H_f^H over every solved frequency, once per lag row, and
        # the line search can take dozens per iteration - so it runs for tens of minutes
        # to hours with nothing else to print in the meantime. Silent, that is
        # indistinguishable from a hang.
        S, (C, _Ca) = xspec.solve_lagged(H, w, Tgt, E, ph0, iters=a.iters, verbose=True,
                                         wa=a.wa, trace=tr, freq_keep=keep_f)
    elif a.solver == "factor":
        bands = None
        if a.fit_bands:
            import glob, bandpass
            bands = []
            for spec_b in a.fit_bands.split(","):
                if spec_b.strip() == "all":
                    # the unfiltered FC itself as one of the terms: band shapes alone leave
                    # the power mix across bands - which sets the unfiltered FC - free
                    bands.append((np.ones(len(idx)), Tgt, 1.0 / len(a.fit_bands.split(",")),
                                  "all"))
                    continue
                lo_b, hi_b = (float(v) for v in spec_b.split("-"))
                hits = glob.glob(os.path.join(a.band_dir,
                                              f"*_band-{lo_b:g}-{hi_b:g}Hz_spearmanfc.npy"))
                if len(hits) != 1:
                    raise SystemExit(f"  no single band FC for {spec_b} in {a.band_dir}")
                tb = fc_score.FCTarget(c, fc_path=hits[0], centre=a.centre, verbose=False)
                if not np.array_equal(tb.vertices, t.vertices):
                    raise SystemExit(f"  {hits[0]} is on different vertices from the target")
                raw_b = np.asarray(tb.target_fc()[np.ix_(sub, sub)], np.float64)
                raw_b = (raw_b - raw_b.mean(0, keepdims=True) - raw_b.mean(1, keepdims=True)
                         + raw_b.mean())          # as `raw` is
                rb = bandpass.transfer_response(idx, ref_frames, clock["frame_s"], lo_b, hi_b)
                bands.append((rb, normal_scores(raw_b, iu), 1.0 / len(a.fit_bands.split(",")),
                              f"{lo_b:g}-{hi_b:g}"))
            print(f"  fitting FC within {len(bands)} bands: {a.fit_bands} Hz, equal weights",
                  flush=True)
        S, C, s_fac = xspec.solve_factor(H, w, Tgt, rank=a.rank, maxfun=a.maxfun,
                                         seed=a.factor_seed, trace=tr, log_every=max(1, a.maxfun // 10),
                                         reg=(xspec.prank_ratio(w) if a.prank_mu else None),
                                         mu=a.prank_mu, return_factor=True, bands=bands)
    else:
        S, C = xspec.solve(H, w, Tgt, iters=a.iters, verbose=False, nblock=nb,
                           share=a.share_input, trace=tr, freq_keep=keep_f, spec=spec,
                           val_H=None if a.select_iters else Hv,
                           val_Ct=None if a.select_iters else val_Ct)
    if Lw is not None:
        S = xspec.unwhiten(S, Lw)
    from scipy.stats import spearmanr
    print(f"  solve: pearson vs raw {np.corrcoef(C[iu], raw[iu])[0,1]:+.4f}, "
          f"spearman vs raw {spearmanr(C[iu], raw[iu]).statistic:+.4f}")
    if a.lag_taus:
        # solve_lagged's trace is the objective per accepted step, a float, where solve's
        # is a dict of convergence fields. Same list, different contents.
        print(f"  lagged solve: joint objective {tr[-1]:.4f} after {len(tr)-1} accepted "
              f"steps of {a.iters}"
              + ("" if len(tr) < 3 else
                 "; last 5 gains " + ", ".join(f"{tr[i+1]-tr[i]:+.1e}"
                                               for i in range(max(0, len(tr)-6),
                                                              len(tr)-1))))
        rep = None
    else:
        rep = tr[-1]
    if rep is not None and "stopped_at" in rep:
        print(f"  early stopping on {len(val)} held-out vertices: best spearman "
              f"{rep['held_out']:+.4f} at step {rep['stopped_at']} of {rep['iters']} "
              f"(objective there was still climbing to {rep['final']:.4f})")
    elif rep is not None:
        tail = tr[-6:-1] if len(tr) > 6 else tr[:-1]
        print(f"  convergence: objective {rep['final']:.4f} after {rep['steps']} accepted "
              f"steps of {rep['iters']}"
              + (f", STALLED at {rep['stalled_at']}" if rep['stalled_at'] is not None
                 else "; last 5 gains "
                      + ", ".join(f"{tail[i+1]-tail[i]:+.1e}" for i in range(len(tail)-1))))

    for it in range(a.rank_iters):
        Tm = np.zeros_like(raw)
        Tm[iu] = quantile_match(raw[iu], C[iu])
        Tm = Tm + Tm.T
        Tm = Tm - Tm.mean(0, keepdims=True) - Tm.mean(1, keepdims=True) + Tm.mean()
        S, C = xspec.solve(H, w, Tm, iters=a.iters, verbose=False,
                           nblock=nb, share=a.share_input)
        print(f"  rank iteration {it+1}: spearman vs raw "
              f"{spearmanr(C[iu], raw[iu]).statistic:+.4f}")

    sims, gaps, rks, affs = [], [], [], []
    # Draws 1.. are scored in a pool while draw 0 runs here. Draw 0 stays in this process
    # because its frames and drive are the ones written to disk, and 134 MB per draw
    # through a pipe would cost more than the realisation does. A run_fn case - switching
    # medium, or coupling - keeps every draw here: the callback is a closure, so it does
    # not pickle.
    pool = res = None
    Kscore = (surface_smooth.smoothing_matrix(c, a.smooth_fwhm) if a.smooth_fwhm > 0
              else None)
    if a.workers > 1 and a.draws > 1 and nb == 1 and cpl is None:
        rest = [xspec.realise(S, idx, a.frames, ref_frames=ref_frames, seed=1000 + d)
                for d in range(1, a.draws)]
        pool, res = xspec.parallel_scores(c, t, p, rest, save, P, kern, a.workers,
                                          band=bp, frame_s=fs_bp, segment=seg_fr,
                                          smooth=Kscore, hrf=a.hrf)
        print(f"  draws 2-{a.draws} scored over {min(a.workers, len(rest))} workers",
              flush=True)
    for d in range(1 if pool is not None else a.draws):
        if nb == 1:
            A = xspec.realise(S, idx, a.frames, ref_frames=ref_frames, seed=1000 + d)
            run_fn = None
        else:
            A = regimes.realise_switching(S, idx, a.frames, ref_frames, nb, sched_f,
                                          w=w, seed=1000 + d)
            steps = np.repeat(sched_f, save)
            run_fn = (lambda dr, nsteps, sv: regimes.run_switching(
                c, dr, ps, steps[:nsteps], nsteps, sv, dt))
        if cpl is not None and run_fn is None:
            run_fn = (lambda dr, nsteps, sv: bo_step.fl.run(
                c, dr, p, nsteps, sv, coupling=cpl))
        r = xspec.score_realisation(c, t, p, A, save=save, profiles=P,
                                    run_fn=run_fn, kernel=kern, band=bp, frame_s=fs_bp,
                                    segment=seg_fr, smooth=Kscore, hrf=a.hrf)
        sims.append(r["sim"]); gaps.append(r["gap"]); rks.append(r["rank"])
        if "sim_aff" in r:
            affs.append(r["sim_aff"])
        if d == 0:
            if nb > 1:
                regimes.epoch_profile(r["frames"], sched_f, a.epoch, nb)
            np.save(os.path.join(RESULTS, f"frames_{a.tag}.npy"), r["frames"])
            np.save(os.path.join(RESULTS, f"drive_{a.tag}.npy"), r["drive"].Aser)
    if pool is not None:
        for sim, gap, rk, sa in res.get():
            sims.append(sim); gaps.append(gap); rks.append(rk)
            if sa == sa:                       # NaN when the target has no affinity
                affs.append(sa)
        pool.close(); pool.join()
    # pad, ref_frames and the clock go in the file. Without them a reader has to guess
    # what frequency a solved bin is, and piece_power's answer depends on that guess.
    # A factored solve stores its factor, and drops the full cross-spectrum once K > 512,
    # where it is 7.6 GB against ~80 MB (xspec.load_S rebuilds it bit for bit). Only if the
    # factor still reproduces the S in hand: whitening or a later re-solve would change S
    # without changing it, and then the full array is all there is.
    if s_fac is not None and not all(
            np.array_equal(xspec.factor_to_S(s_fac[0][f:f + 1], s_fac[1])[0], S[f])
            for f in (0, len(S) // 2, len(S) - 1)):
        print("  S no longer matches the solve's factor; storing the full array")
        s_fac = None
    store = dict(S=S) if (s_fac is None or S.shape[1] <= 512) else {}
    if s_fac is not None:
        store.update(S_L=s_fac[0], S_tr=s_fac[1])
    np.savez(os.path.join(RESULTS, f"xspec_{a.tag}.npz"), **store, idx=idx, x=x,
             save=save, labels=labels, tags=np.array(tags, dtype=object),
             pad=a.pad, ref_frames=ref_frames,
             frame_s=(clock["frame_s"] if clock else np.nan),
             band=np.array(bp if bp else (np.nan, np.nan)), segment=seg_fr,
             hrf=bool(a.hrf),
             fc_path=(a.fc_path or ""), H_w=w, regions=a.regions, split=a.split,
             sub=sub, impulse_frames=a.impulse_frames, nfreq=a.nfreq,
             medoid_from=(a.medoid_from or ""), profiles=P,
             maps=np.array(p.get("maps", ()), dtype=object),
             map_a=np.asarray(p.get("a", ()), float),
             map_b=np.asarray(p.get("b", ()), float),
             map_clip=a.map_clip, decimate=a.decimate, smooth_fwhm=a.smooth_fwhm,
             fit_bands=a.fit_bands,
             # The realised score, in the file that holds the solve. Without it the only
             # trace of what a run scored is stdout, and a tag whose log is gone cannot be
             # compared against anything without re-realising it - which is how +0.6930
             # came to exist solely as prose in a handoff note.
             sim=float(np.mean(sims)), sim_sd=float(np.std(sims)),
             gap=float(np.mean(gaps)), field_rank=float(np.mean(rks)),
             realise_seconds=float(a.seconds if a.oversample else np.nan),
             realise_frames=int(a.frames), draws=int(a.draws),
             **provenance.stamp(a))
    print(f"\n  realised over {a.frames} frames, {a.draws} draws: "
          + (f"AFFINITY sim {np.mean(affs):+.4f} +- {np.std(affs):.4f}   " if affs else "")
          + f"sim {np.mean(sims):+.4f} +- {np.std(sims):.4f}   "
          + f"gap {np.mean(gaps):.3f}   rank {np.mean(rks):.1f}")


if __name__ == "__main__":
    main()
