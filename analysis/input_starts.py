"""Were the findings on the fitted input already in the solver's random start?

`xspec.solve_factor` starts from S = L L^H with L standard normal, rank 20, drawn from
default_rng(seed). At the slowest frequencies the fitted input is still close to it. Here
the start itself is used as the input, before any fitting, and goes through the analyses of
analysis/input_zones.py and the patch categories of analysis/interplay.py unchanged.

  python analysis/input_starts.py corr                  # fitted input against its own start, by frequency
  python analysis/input_starts.py transfer              # the medium's transfer fields (cached)
  python analysis/input_starts.py split --seeds 0,1,2   # flow splits and categories of unfitted starts
  python analysis/input_starts.py check                 # every finding against the range of the starts"""
import _path  # noqa: F401
import os, argparse, csv
import numpy as np

from paths import RESULTS
import waves, xspec
import input_zones as iz
from interplay import geometry, cortex_patches, combine_at

OUT = os.path.join(iz.ROOT, "docs/framing/sessions/logs/5")
FIGS = os.path.join(iz.ROOT, "docs/figures/sessions/5")
REF, OTHER, GRAD = "nobp_sm6_s3_box", "nobp_sm6_s3_seed1_box", "nobp_sm6_s3_grad_box"
FITS = ((REF, 0, "reference"), (OTHER, 1, "other start"))
SEEDS = range(12)


def start_S(seed, shape):
    """the input solve_factor begins from: shape (nf, K, rank)"""
    nf, K, r = shape
    h = nf * K * r
    v = np.random.default_rng(seed).standard_normal(2 * h) * (1.0 / np.sqrt(K * r))
    L = (v[:h] + 1j * v[h:]).reshape(nf, K, r)
    return L @ np.conj(L).transpose(0, 2, 1)


def load(tag):
    return np.load(os.path.join(RESULTS, f"xspec_{tag}.npz"), allow_pickle=True)


def scorr(A, B):
    return np.array([np.vdot(a, b).real / (np.linalg.norm(a) * np.linalg.norm(b)) for a, b in zip(A, B)])


def grid_of(run):
    hzb = run["idx"] / run["ref_frames"] / run["frame_s"]
    g = np.unique([int(np.argmin(np.abs(np.log(hzb / f)))) for f in np.geomspace(0.005, 0.5, 14)])
    return hzb, g


def cmd_corr(a):
    L = []; say = lambda s="": (L.append(s), print(s))
    z = load(REF); shape = z["S_L"].shape
    hzb = z["idx"] / int(z["ref_frames"]) / float(z["frame_s"])
    g = np.unique([int(np.argmin(np.abs(np.log(hzb / f)))) for f in np.geomspace(0.005, 0.5, 14)])
    col = {}
    St = {s: start_S(s, shape)[g] for s in SEEDS}
    Sf = {t: np.asarray(xspec.load_S(load(t)))[g] for t, _, _ in FITS}
    for t, s, n in FITS:
        col[f"{n} with own start"] = scorr(Sf[t], St[s])
    col["reference with other start's start"] = scorr(Sf[REF], St[1])
    un = np.array([scorr(St[i], St[j]) for i in SEEDS for j in SEEDS if i < j])
    col["two unrelated starts (mean)"] = un.mean(0)
    G = np.asarray(xspec.load_S(load(GRAD)))[g]; I = np.broadcast_to(np.eye(G.shape[1]), G.shape)
    col["other solver with its start (identity)"] = scorr(G, I)
    dg = np.einsum("fkk->fk", G).real
    col["other solver: off-diagonal share of |S|^2"] = 1 - (dg ** 2).sum(1) / (np.abs(G) ** 2).sum((1, 2))
    say(f"S correlation by frequency; start: standard normal factor, shape {shape}")
    say("Hz      " + " | ".join(col))
    for i, h in enumerate(hzb[g]):
        say(f"{h:.4f}  " + " | ".join(f"{v[i]:+.3f}" for v in col.values()))
    with open(os.path.join(OUT, "starts_corr.txt"), "w") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "starts_corr.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["hz"] + list(col))
        w.writerows([f"{h:.4f}"] + [f"{v[i]:.4f}" for v in col.values()] for i, h in enumerate(hzb[g]))


def cmd_transfer(a):
    from mesh_cache import load_cortex
    c = load_cortex("fsaverage5", verbose=False); run = waves.load_run(c, REF)
    hzb, g = grid_of(run)
    H, _, _ = waves.transfer_fields(c, run, hzb[g], velocity=True)
    print("transfer fields ready", H.shape)


def cmd_split(a):
    from mesh_cache import load_cortex
    c = load_cortex("fsaverage5", verbose=False); S = waves.Surface(c)
    shape = load(REF)["S_L"].shape
    for seed in [int(s) for s in a.seeds.split(",")]:
        tag = f"start{seed}"
        run = dict(waves.load_run(c, REF), S=start_S(seed, shape), name=tag)
        iz.split_run(c, S, run, tag, 8.3333)
        K = len(run["tags"]); D, _, adj = geometry(c, S, run["labels"], K)
        g1 = np.load(os.path.join(iz.ROOT, "data", "cache", f"cortical_maps_{c.mesh}.npz"))["grad1"]
        patches = cortex_patches(c, S, 15.0, 10.0, g1)
        hzb, g = grid_of(run)
        H, U, depth = waves.transfer_fields(c, run, hzb[g], velocity=True)
        rows = [combine_at(run, patches, H[i], U[i], depth, np.asarray(c.A), np.asarray(c.m.vertex_normal), S, D, adj, b, 3)
                for i, b in enumerate(g)]
        np.savez(os.path.join(RESULTS, f"interplay_combine_all_{tag}.npz"), rows=np.array(rows, object), hz=hzb[g])
        print(f"{tag} done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("corr", "transfer", "split", "check"))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    a = ap.parse_args()
    dict(corr=cmd_corr, transfer=cmd_transfer, split=cmd_split,
         check=lambda a: __import__("input_starts_check").cmd_check(a))[a.cmd](a)
