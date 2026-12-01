"""Part 2 check: capability versus use. At each of 150 patches over the whole cortex and each
of the 14 frequencies, what the input's timing COULD do to the energy flow through the patch,
set against what the fitted input DOES, and against what the six controls do. No fitting.

For a drive with cross-spectrum Sf (total power T = tr Sf) and a patch's flux matrix M along
a direction, the time-averaged flux is tr(M Sf). The hardest push any drive with the same
total power can make is T x lambda_max(M), by putting all its power on the top eigenvector
(the steering pattern). Two readings per patch:

  efficiency  |net flux| / (T x the best lambda_max over directions in the patch plane):
              the share of the possible push that the drive achieves, in whatever direction
              it pushes
  loading     v^H Sf v / (T / K) for the patch's best pattern v along the drive's own net
              direction: how much of the drive's power lies on that pattern, relative to an
              even spread (1 = no more than chance, for random v)
  converging  whether the flow through the patch runs inward (outward readout < 0)

Controls (interplay.control_drive): random - same eigenvalues, random patterns, which also
reassigns loudness; timing - same loudness and coherence sizes, random lags."""
import os, sys
ROOT = "/home/user/CCFD"
sys.path[:0] = [os.path.join(ROOT, d) for d in ("core", "fit", "targets", "analysis", "viz")]
os.chdir(ROOT)
import numpy as np
import waves
from interplay import geometry, cortex_patches, steering_matrices, control_drive
from paths import RESULTS

TAGS = [("nobp_sm6_s3_box", "main"), ("nobp_sm6_s3_seed1_box", "other start (A5)"),
        ("nobp_sm6_s3_grad_box", "other solver (A5)")]
DRIVES = [("fitted", 0)] + [(k, s) for k in ("random", "timing") for s in range(3)]
NTH = 24


def patch_numbers(M, Sf, K):
    T = float(np.trace(Sf).real)
    Fa, Fc = (float(np.real(np.trace(M[k] @ Sf))) for k in ("along", "across"))
    mag = float(np.hypot(Fa, Fc))
    n = np.array([Fa, Fc]) / max(mag, 1e-30)
    Mn = n[0] * M["along"] + n[1] * M["across"]
    ev, X = np.linalg.eigh(Mn)
    v = X[:, -1]
    load = float((v.conj() @ Sf @ v).real / (T / K))
    Fe = float(np.real(np.trace(M["expand"] @ Sf)))
    pw = float(np.real(np.trace(M["G"] @ Sf)))
    return mag / T, load, Fe, pw, ev[-1]


def capability(M):
    """The best lambda_max over directions in the patch plane (unit total power)."""
    th = np.linspace(0, np.pi, NTH, endpoint=False)
    best = 0.0
    for t in th:
        ev = np.linalg.eigvalsh(np.cos(t) * M["along"] + np.sin(t) * M["across"])
        best = max(best, ev[-1], -ev[0])
    return float(best)


def run_tag(c, S, g1, tag):
    run = waves.load_run(c, tag)
    K = len(run["tags"])
    patches = cortex_patches(c, S, 15.0, 10.0, g1)
    hzb = run["idx"] / run["ref_frames"] / run["frame_s"]
    grid = np.unique([int(np.argmin(np.abs(np.log(hzb / f)))) for f in np.geomspace(0.005, 0.5, 14)])
    H, U, depth = waves.transfer_fields(c, run, hzb[grid], velocity=True, verbose=False)
    area, nrm = np.asarray(c.A), np.asarray(c.m.vertex_normal)
    drives = {f"{k}{s if k != 'fitted' else ''}": control_drive(run, k, s)["S"] for k, s in DRIVES}
    nf, npch = len(grid), len(patches)
    ck = os.path.join(ROOT, "docs/framing/logs/capuse", f"partial_{tag}.npz")
    if os.path.exists(ck):
        z = np.load(ck, allow_pickle=True)
        out, cap, done = z["out"].item(), z["cap"], int(z["done"])
    else:
        out = {d: {k: np.zeros((nf, npch)) for k in ("eff", "load", "Fe", "pw")} for d in drives}
        cap, done = np.zeros((nf, npch)), 0
    for fi, b in enumerate(grid):
        if fi < done:
            continue
        Sfs = {d: 0.5 * (Sd[b] + Sd[b].conj().T) for d, Sd in drives.items()}
        for p, P in enumerate(patches):
            M = steering_matrices(P, H[fi], U[fi], depth, area, nrm, S.V)
            cap[fi, p] = capability(M)
            for d, Sf in Sfs.items():
                e, l, Fe, pw, _ = patch_numbers(M, Sf, K)
                o = out[d]
                o["eff"][fi, p], o["load"][fi, p], o["Fe"][fi, p], o["pw"][fi, p] = e, l, Fe, pw
        for d in drives:
            out[d]["eff"][fi] /= cap[fi]
        np.savez(ck, out=np.array(out, object), cap=cap, done=fi + 1)
        print(f"    {tag} {hzb[grid][fi]:.4f} Hz done", flush=True)
    os.remove(ck)
    return dict(hz=hzb[grid], out=out, cap=cap, K=K, npatch=npch)


def report(r, name):
    hz, o = r["hz"], r["out"]
    x = hz * 8.3333
    ctl = [d for d in o if d != "fitted"]
    print(f"\n{name}: {r['npatch']} patches. Per frequency, median over patches "
          f"(controls: range of the six medians)")
    print(f"  {'Hz':>6s} {'cyc/dec':>7s}   {'efficiency: fit / controls':28s} "
          f"{'loading: fit / controls':26s} {'converging: fit / controls':26s} "
          f"fit beats all 6 controls on efficiency at")
    for fi in range(len(hz)):
        ef = np.median(o["fitted"]["eff"][fi]); ec = [np.median(o[d]["eff"][fi]) for d in ctl]
        lf = np.median(o["fitted"]["load"][fi]); lc = [np.median(o[d]["load"][fi]) for d in ctl]
        cf = np.mean(o["fitted"]["Fe"][fi] < 0); cc = [np.mean(o[d]["Fe"][fi] < 0) for d in ctl]
        beat = np.mean(o["fitted"]["eff"][fi] > np.max([o[d]["eff"][fi] for d in ctl], 0))
        print(f"  {hz[fi]:6.4f} {x[fi]:7.2f}   {ef:6.1%} / {min(ec):5.1%}-{max(ec):5.1%}      "
              f"{lf:6.1f} / {min(lc):4.1f}-{max(lc):4.1f}        "
              f"{cf:4.0%} / {min(cc):3.0%}-{max(cc):3.0%}              {beat:4.0%} of patches")


if __name__ == "__main__":
    from mesh_cache import load_cortex
    c = load_cortex("fsaverage5", verbose=False)
    S = waves.Surface(c)
    g1 = np.load(os.path.join(ROOT, "data", "cache", "cortical_maps_fsaverage5.npz"))["grad1"]
    tags = sys.argv[1:] or [t for t, _ in TAGS]
    for tag in tags:
        f = os.path.join(ROOT, "docs/framing/logs/capuse", f"capuse_{tag}.npz")
        if os.path.exists(f):
            r = np.load(f, allow_pickle=True)["r"].item()
        else:
            r = run_tag(c, S, g1, tag)
            np.savez(f, r=np.array(r, object))
        report(r, dict(TAGS).get(tag, tag))
