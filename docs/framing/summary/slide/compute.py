"""Numbers behind the fitting graphic, all from the reference solve: one input's wave over time,
and parcel FC predicted for an input directly (sum_f w 2 Re H S H^H), at the solver's random
start and after fitting, next to the real FC and the FC of a full simulation.

Needs the reference solve (docs/framing/sessions/README.md, "The reference solve").

  python docs/framing/summary/slide/compute.py fitting_numbers.npz
"""
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../..'))
OUT = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(ROOT, 'analysis')); os.chdir(ROOT)
import _path  # noqa
import numpy as np, time
from mesh_cache import load_cortex
import waves, fluid as fl, units, timescale, surface_smooth, fc_score
c = load_cortex("fsaverage5", verbose=False)
run = waves.load_run(c, "nobp_sm6_s3_box")
p, save, P, nfr = run["p"], run["save"], run["profiles"], 384
tags = [str(t) for t in run["tags"]]
z = np.load('results/xspec_nobp_sm6_s3_box.npz', allow_pickle=True)
t = fc_score.FCTarget(c, fc_path=str(z["fc_path"]), centre="double", verbose=False)
cols = np.asarray(t.cols)[z["sub"]]                          # the 2,000 vertices the fit compares
K6 = surface_smooth.smoothing_matrix(c, 6.0).tocsr()[cols].astype(np.float32)
lab = np.asarray(c.lab)[cols]; ids = np.array(sorted(set(lab[lab > 0].tolist())))
s, dt, g, Hd = fl.build(c, p, sponge=True); dt = np.float32(dt)
K = len(P); Pt = np.ascontiguousarray(P.T, np.float32) / np.float32(save)
h = np.zeros((c.nV, K), np.float32); ue = np.zeros((s.nE, K), np.float32); Hd = Hd[:, None]
show = [k for k, t in enumerate(tags) if t.startswith(('3b', 'G_3b', 'V1', 'A1', 'G_A1'))]
R = np.zeros((nfr, len(cols), K), np.float32); F = np.zeros((nfr, c.nV, len(show)), np.float32)
acc = np.zeros_like(h); t0 = time.time()
for n in range(nfr * save):
    if n < save: h += Pt
    ue, h = s.step_b(ue, h, dt, g, Hd)
    acc += h
    if n % save == 0:
        q = acc / save; acc[:] = 0
        R[n // save] = K6 @ q; F[n // save] = h[:, show]
    if n in (200, 2000): print(n, f'{time.time()-t0:.0f}s', flush=True)
S, idx, w = z["S"], z["idx"], z["H_w"]
pad = int(z["pad"]); kern = units.smoothing_kernel(timescale.bold_fwhm_frames(run["frame_s"]))
kr = units.kernel_response(kern, pad // 2 + 1, pad)[idx]
H = np.empty((len(idx), len(cols), K), np.complex64)
for k in range(K): H[:, :, k] = (np.fft.rfft(R[:, :, k], n=pad, axis=0)[idx] * kr[:, None])
del R
def corr(C):
    d = np.sqrt(np.diag(C)); return C / d[:, None] / d[None]
def fc(S):
    C = np.zeros((len(cols), len(cols)))
    for f in range(len(idx)): C += w[f] * 2 * ((H[f] @ S[f].astype(np.complex64)) @ H[f].conj().T).real
    return corr(C)
dc = lambda C: C - C.mean(0) - C.mean(1)[:, None] + C.mean()
G = np.stack([(lab == i) / (lab == i).sum() for i in ids])
par = lambda C: G @ dc(C) @ G.T
iu = np.triu_indices(len(cols), 1); from scipy.stats import spearmanr
match = lambda A, B: float(spearmanr(dc(A)[iu], dc(B)[iu]).statistic)
rng = np.random.default_rng(0); nf = len(idx); half = nf * K * 20
L = rng.standard_normal(2 * half) / np.sqrt(K * 20)
L0 = L[:half].reshape(nf, K, 20) + 1j * L[half:].reshape(nf, K, 20)
S0 = L0 @ L0.conj().transpose(0, 2, 1)
frames = np.load('results/frames_nobp_sm6_s3_box.npy', mmap_mode='r'); print('frames', frames.shape)
real = np.asarray(t.target_fc()[np.ix_(z["sub"], z["sub"])], float)
X = np.asarray(frames[50:], np.float32); X = (K6 @ X.T).T if X.shape[1] == c.nV else X
sim = np.corrcoef(X.T)
C0, C1 = fc(S0), fc(S)
print('match with the real FC: start %.3f, fitted %.3f, simulated %.3f' % (match(C0, real), match(C1, real), match(sim, real)))
np.savez(OUT, C0=par(C0), C1=par(C1), real=par(real), sim=par(sim), m=[match(C0, real), match(C1, real), match(sim, real)], ids=ids, frames=np.asarray(frames[300:420]), tags=np.array(tags), show=np.array(show), F=F, idx=idx, S=S,
         frame_s=run["frame_s"], labels=run["labels"], ref=z["ref_frames"], w=w)
print('done', f'{time.time()-t0:.0f}s')
