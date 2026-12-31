"""Search graded media (speed and damping by myelin, thickness, sulcal depth) in the current
set-up: the 100-channel hybrid input, the unfiltered group FC, the TR/4 clock, 6 mm smoothing,
map tails clipped and median speed and decay matched to the uniform reference.

The cheap score of one medium is the fit of a reduced solve: the same factored solver at the
same rank, on fewer vertices and fewer evaluations, with no simulated realisation. Two things
make it cheap. The impulse responses are integrated for all channels together in compiled
code, leaving out rotation (inertial period 7675 s against a decay of 8.33 s). And the solve's
cost goes as the square of the vertex count.

  python fit/graded_search.py check                       # the fast impulses against best_fit's
  python fit/graded_search.py rank --nvert 600 --maxfun 60  # the media with known full scores
  python fit/graded_search.py search --evals 250          # random starts, then Bayesian optimisation

Every candidate is appended to a json-lines file, so a search resumes where it stopped.
"""
import _path  # noqa: F401
import os, sys, json, time, argparse
import numpy as np
from numba import njit, prange

from mesh_cache import load_cortex
from paths import ROOT, RESULTS
import fc_score, xspec, bo_step, units, timescale, surface_smooth
import fluid as fl
from best_fit import BEST_X

FC = os.path.join(RESULTS, "fc/nobp/group-RBCNKI100nobp_hemi-L_space-fsaverage5_mask-glasser_spearmanfc.npy")
BASIS = os.path.join(RESULTS, "xspec_asc_first_area_100.npz")
NAMES = [f"{r}:{m}" for r in ("speed", "damping") for m in fl.MAPS_DEFAULT]
DECAY_S, SPREAD, OVERSAMPLE, IMPULSE_DECAYS = 8.3333, 4.5, 4, 7.0
LIM = fl.COEF_LIM
# media with a known full-pipeline score (docs/framing/logs/a6/a6_compare.txt, build_mapsmm_s3.txt)
KNOWN = [("uniform", [0, 0, 0, 0, 0, 0], .7568, .0014),
         ("older weights", list(BEST_X[4:10]), .7388, .0046),
         ("speed:myelin -0.30", [-.30, 0, 0, 0, 0, 0], .7358, .0031),
         ("speed:myelin -0.15", [-.15, 0, 0, 0, 0, 0], .7458, .0036),
         ("speed:myelin +0.15", [.15, 0, 0, 0, 0, 0], .7565, .0052),
         ("speed:myelin +0.30", [.30, 0, 0, 0, 0, 0], .7494, .0061),
         ("damping:thickness -0.30", [0, 0, 0, 0, -.30, 0], .7569, .0034),
         ("damping:thickness -0.15", [0, 0, 0, 0, -.15, 0], .7562, .0004),
         ("damping:thickness +0.15", [0, 0, 0, 0, .15, 0], .7558, .0028),
         ("damping:thickness +0.30", [0, 0, 0, 0, .30, 0], .7570, .0019)]


def coef_string(x):
    """The --map-coefs argument for six weights."""
    return ",".join(f"{n}={v:.4f}" for n, v in zip(NAMES, x) if abs(v) >= 5e-5)


@njit(parallel=True, fastmath=True, cache=True)
def _impulses(P, Ei, Ej, kg, ld, de, kh, dv, nsteps, save, Kp, Ki, Kd):
    """All channels' responses to one frame of drive, frames averaged over their steps and
    read through the smoothing rows. P (nV, K) -> (K, nframes, nout). xspec.impulse_series
    with RotSWE.step at zero rotation."""
    nV, K = P.shape
    nE, nout, nfr = len(Ei), len(Kp) - 1, (nsteps + save - 1) // save
    B = 8
    out = np.zeros((K, nfr, nout), np.float32)
    for b in prange((K + B - 1) // B):
        k0 = b * B
        nk = min(B, K - k0)
        h = np.zeros((nV, B), np.float32); acc = np.zeros((nV, B), np.float32)
        div = np.zeros((nV, B), np.float32); u = np.zeros((nE, B), np.float32)
        p0 = np.zeros((nV, B), np.float32)
        for v in range(nV):
            for k in range(nk):
                p0[v, k] = P[v, k0 + k] / save
        for n in range(nsteps):
            if n < save:
                for v in range(nV):
                    for k in range(B):
                        h[v, k] += p0[v, k]
            for e in range(nE):
                i, j, g_, l_, d_ = Ei[e], Ej[e], kg[e], ld[e], de[e]
                for k in range(B):
                    un = u[e, k] - g_ * (h[j, k] - h[i, k])
                    if l_ == 0.0:
                        un = np.float32(0.0)
                    f = l_ * un
                    div[i, k] += f; div[j, k] -= f
                    u[e, k] = un * d_
            for v in range(nV):
                a_, d_ = kh[v], dv[v]
                for k in range(B):
                    h[v, k] = (h[v, k] - a_ * div[v, k]) * d_
                    div[v, k] = np.float32(0.0)
                    acc[v, k] += h[v, k]
            if n % save == 0:
                fr = n // save
                for r in range(nout):
                    for q in range(Kp[r], Kp[r + 1]):
                        w, c = Kd[q] / save, Ki[q]
                        for k in range(nk):
                            out[k0 + k, fr, r] += w * acc[c, k]
                acc[:] = np.float32(0.0)
    return out


def solve_reduced(H, w, Tgt, rank, maxfun, seed=0):
    """xspec.solve_factor (same objective, start, optimiser and settings) with the arithmetic
    in single precision. -> (rho, L)."""
    from scipy.optimize import minimize
    nf, nV, K = H.shape
    half = nf * K * rank
    Ctn = Tgt.copy(); np.fill_diagonal(Ctn, 0.0); Ctn = (Ctn / np.linalg.norm(Ctn)).astype(np.float32)
    Hs = np.ascontiguousarray(H * np.sqrt(2.0 * w)[:, None, None]).astype(np.complex64)
    Hc = np.ascontiguousarray(Hs.conj().transpose(0, 2, 1))

    def dc(M):
        return M - M.mean(0, keepdims=True) - M.mean(1, keepdims=True) + M.mean()

    def fg(v):
        L = (v[:half] + 1j * v[half:]).astype(np.complex64).reshape(nf, K, rank)
        X = np.matmul(Hs, L).transpose(1, 0, 2).reshape(nV, -1)
        Xr = np.concatenate([X.real, X.imag], 1)
        C = dc(Xr @ Xr.T); np.fill_diagonal(C, 0.0)
        n = float(np.linalg.norm(C)); rho = float(np.vdot(C, Ctn)) / n
        Y = dc(Ctn / n - (rho / n ** 2) * C) @ Xr
        m = nf * rank
        G = np.matmul(Hc, (Y[:, :m] + 1j * Y[:, m:]).reshape(nV, nf, rank).transpose(1, 0, 2))
        return -rho, -2.0 * np.concatenate([G.real.ravel(), G.imag.ravel()]).astype(np.float64)

    x0 = np.random.default_rng(seed).standard_normal(2 * half) / np.sqrt(K * rank)
    r = minimize(fg, x0, jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxfun, maxfun=maxfun, maxcor=40, ftol=1e-18, gtol=1e-16))
    return -float(r.fun), (r.x[:half] + 1j * r.x[half:]).reshape(nf, K, rank)


def transfer(R, kernel, nfreq=192, n=4096):
    """xspec.transfer on every column, computing only the solved bins."""
    K, nfr, nv = R.shape
    nb = n // 2 + 1
    idx = np.unique(np.round(np.geomspace(1, nb - 1, nfreq)).astype(int))
    F = (np.exp(-2j * np.pi * np.outer(idx, np.arange(nfr)) / n) * units.kernel_response(kernel, nb, n)[idx][:, None])
    X = np.ascontiguousarray(R.transpose(1, 2, 0)).reshape(nfr, nv * K)
    H = np.empty((len(idx), nv * K), np.complex64)
    H.real, H.imag = F.real.astype(np.float32) @ X, F.imag.astype(np.float32) @ X
    return H.reshape(len(idx), nv, K), np.gradient(idx).astype(float), idx


class Setup:
    """Everything that does not depend on the medium."""

    def __init__(self, nvert=600, nhold=1000, decay_s=DECAY_S):
        self.c = c = load_cortex("fsaverage5", verbose=False)
        self.t = t = fc_score.FCTarget(c, fc_path=FC, centre="double", verbose=False)
        z = np.load(BASIS, allow_pickle=True)
        self.P = np.asarray(z["profiles"], np.float32)
        self.clock = timescale.plan(OVERSAMPLE, decay_s=decay_s, spread_mm_s=SPREAD)
        decay_fr = 1.0 / (self.clock["damp"] * self.clock["save"])
        self.nfr = int(np.ceil(IMPULSE_DECAYS * decay_fr / 64.0) * 64)
        self.kern = units.smoothing_kernel(timescale.bold_fwhm_frames(self.clock["frame_s"]))
        full = xspec.medoid_subset(t, 2000)
        self.sub = xspec.medoid_subset(t, nvert)
        rest = np.setdiff1d(np.arange(t.nV), np.union1d(self.sub, full))
        self.hold = np.sort(np.random.default_rng(1).choice(rest, nhold, replace=False))
        K = surface_smooth.smoothing_matrix(c, 6.0)
        self.Ks = K[t.cols[np.concatenate([self.sub, self.hold])]].tocsr()
        Tf = t.target_fc()
        self.Tgt = xspec.normal_scores(self._dc(Tf[np.ix_(self.sub, self.sub)]))
        self.Th = self._dc(Tf[np.ix_(self.hold, self.hold)])
        del Tf

    @staticmethod
    def _dc(M):
        M = np.asarray(M, np.float64)
        return M - M.mean(0, keepdims=True) - M.mean(1, keepdims=True) + M.mean()

    def medium(self, coefs):
        """-> (p, save): best_fit's --map-coefs --map-clip iqr --maps-median-match."""
        c = self.c
        x = BEST_X.copy()
        x[3], x[0] = np.log10(self.clock["save"]), np.log10(self.clock["damp"])
        x[4:10] = 0.0
        pf, save_f, _ = bo_step.unpack(x.copy(), c)      # unpack keeps views of x
        x[4:10] = coefs
        if np.any(np.asarray(coefs) != 0):
            pm = bo_step.unpack(x, c)[0]; pm["map_clip"] = "iqr"
            dt_f, dt_m = (fl.CFL * c.d.min() / float(fl.fields(c, q)[0].max()) for q in (pf, pm))
            cm, sgm = fl.fields(c, pm)
            r_c = float(np.median(cm) * dt_m / dt_f)
            m_s = float(np.median(sgm) * dt_m / 10 ** x[0])
            save_m = int(round(save_f / r_c))
            x[0], x[3] = np.log10(10 ** x[0] * save_f / (save_m * m_s)), np.log10(save_m)
        p, save, _ = bo_step.unpack(x.copy(), c)
        p["map_clip"], p["decimate"] = "iqr", "mean"
        return p, save

    def impulses(self, p, save):
        s, dt, g, H = fl.build(self.c, p)
        l = np.array(s.l, np.float32)
        kg = np.array(dt / s.d, np.float32)
        be = np.zeros(s.nE, bool); be[s.bnd_edge] = True
        l[be] = 0.0
        return _impulses(self.P.T.copy(), s.Ei.astype(np.int32), s.Ej.astype(np.int32), kg, l,
                         (1 / (1 + dt * s.sig_e)).astype(np.float32),
                         (dt * H * s._invA).astype(np.float32),
                         (1 / (1 + dt * s.sig_v)).astype(np.float32),
                         self.nfr * save, save, self.Ks.indptr.astype(np.int32),
                         self.Ks.indices.astype(np.int32), self.Ks.data.astype(np.float32))

    def score(self, coefs, maxfun=60, rank=20):
        """-> dict: `rho` the reduced solve's fit, `held` the Spearman of its predicted FC
        against the target on vertices neither this solve nor the full one uses."""
        from scipy.stats import spearmanr
        t0 = time.time()
        p, save = self.medium(coefs)
        R = self.impulses(p, save)
        t1 = time.time()
        H, w, _ = transfer(R, self.kern)
        n = len(self.sub)
        t2 = time.time()
        rho, L = solve_reduced(H[:, :n], w, self.Tgt, rank, maxfun)
        X = (H[:, n:] * np.sqrt(2 * w)[:, None, None]) @ L
        X = X.transpose(1, 0, 2).reshape(X.shape[1], -1)
        # correlation, not covariance: the scored FC is of standardised time series
        X /= np.sqrt((np.abs(X) ** 2).sum(1))[:, None]
        iu = np.triu_indices(len(X), 1)
        held = float(spearmanr(self._dc(X.real @ X.real.T + X.imag @ X.imag.T)[iu], self.Th[iu]).statistic)
        return dict(x=[float(v) for v in coefs], rho=rho, held=held, save=save,
                    t_imp=round(t1 - t0, 1), t_fft=round(t2 - t1, 1), t_solve=round(time.time() - t2, 1))


def cmd_check(a):
    S = Setup(a.nvert)
    x = KNOWN[1][1]
    for nm, x in (KNOWN[0][:2], KNOWN[1][:2]):
        p, save = S.medium(x)
        t0 = time.time(); R = S.impulses(p, save); t1 = time.time() - t0
        s, dt, g, H = fl.build(S.c, p)
        e = []
        for k in (0, 40, 99):
            f = xspec.impulse_series(s, dt, g, H, S.P[k], S.nfr * save, save, True)
            f = (S.Ks @ f.T).T
            e.append(np.linalg.norm(R[k] - f) / np.linalg.norm(f))
        print(f"  {nm}: save {save}, {S.nfr} frames, all 100 channels in {t1:.1f} s; relative "
              f"difference from the full integrator (channels 0, 40, 99) "
              + ", ".join(f"{v:.1e}" for v in e), flush=True)


def cmd_solvecheck(a):
    S = Setup(a.nvert, 100)
    p, save = S.medium(KNOWN[0][1])
    R = S.impulses(p, save)[:, :, :len(S.sub)]
    H, w, _ = xspec.transfer(R, np.arange(len(S.sub)), 192, kernel=S.kern, n=4096)
    print(f"  transfer function, relative difference from xspec.transfer: "
          f"{np.linalg.norm(transfer(R, S.kern)[0] - H) / np.linalg.norm(H):.1e}", flush=True)
    for mf in (10, a.maxfun):
        t0 = time.time(); r1 = solve_reduced(H, w, S.Tgt, 20, mf)[0]; t1 = time.time()
        tr = []; xspec.solve_factor(H, w, S.Tgt, rank=20, maxfun=mf, verbose=False, trace=tr); t2 = time.time()
        print(f"  {len(S.sub)} vertices, {mf} evaluations: single precision {r1:.6f} ({t1 - t0:.0f} s), "
              f"xspec.solve_factor {tr[-1]['final']:.6f} ({t2 - t1:.0f} s)", flush=True)


def cmd_rank(a):
    from scipy.stats import spearmanr
    S = Setup(a.nvert)
    print(f"  reduced solve: {len(S.sub)} vertices, {a.maxfun} evaluations, rank 20")
    print(f"  {'medium':<26s}{'full score':>20s}{'cheap fit':>11s}{'held-out':>10s}   seconds imp/fft/solve")
    rows = []
    for nm, x, sim, sd in KNOWN:
        r = S.score(x, a.maxfun); rows.append((sim, r["rho"], r["held"]))
        print(f"  {nm:<26s}{sim:>10.4f} +- {sd:.4f}{r['rho']:>11.5f}{r['held']:>10.5f}   "
              f"{r['t_imp']}/{r['t_fft']}/{r['t_solve']}", flush=True)
    A = np.array(rows)
    for j, nm in ((1, "cheap fit"), (2, "held-out")):
        print(f"  {nm} against the full score, 10 media: Spearman {spearmanr(A[:, 0], A[:, j]).statistic:+.3f}, "
              f"Pearson {np.corrcoef(A[:, 0], A[:, j])[0, 1]:+.3f}")


_S = {}


def _init(nvert, maxfun):
    _S.update(setup=Setup(nvert), maxfun=maxfun)


def _score(job):
    n, how, x = job
    r = _S["setup"].score(x, _S["maxfun"]); r.update(n=n, how=how)
    return r


def propose(done, q, seed, gap=0.10):
    """q candidates by expected improvement. After each pick the model takes its own prediction
    there as if observed, so the picks of one batch spread out. Every pick differs from every
    medium already tried by at least `gap` in some weight: without this the search settles on one
    point and repeats it, because repeats differ by the solve's own numerical scatter (~0.0005)."""
    import warnings
    from scipy.optimize import minimize
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor as GP
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(seed)
    X = np.array([d["x"] for d in done]) / LIM
    y = np.array([d["rho"] for d in done]); y = (y - y.mean()) / y.std()
    k = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(np.ones(6), (0.05, 50), nu=2.5) + WhiteKernel(1e-4, (1e-8, 1e-1))
    k = GP(k, n_restarts_optimizer=2, random_state=seed).fit(X, y).kernel_
    out = []
    for _ in range(q):
        gp = GP(k, optimizer=None).fit(X, y)

        def ei(p):
            mu, sd = gp.predict(np.atleast_2d(p), return_std=True)
            sd = np.maximum(sd, 1e-9); z = (mu - y.max()) / sd
            return (mu - y.max()) * norm.cdf(z) + sd * norm.pdf(z)
        far = lambda P: np.abs(P[:, None] - X[None]).max(2).min(1) >= gap / LIM - 1e-9
        C = np.concatenate([rng.uniform(-1, 1, (4000, 6))] + [
            np.clip(X[np.argsort(-y)[:5]].repeat(400, 0) + rng.normal(0, s, (2000, 6)), -1, 1) for s in (.1, .3)])
        C = C[far(C)]
        v = ei(C)
        res = [minimize(lambda p: -np.log(ei(p)[0] + 1e-300), C[i], bounds=[(-1, 1)] * 6, method="L-BFGS-B",
                        options=dict(maxiter=30)) for i in np.argsort(-v)[:4]]
        res = [r for r in res if far(r.x[None])[0]]
        p = min(res, key=lambda r: r.fun).x if res else C[np.argmax(v)]
        out.append((p * LIM).round(4).tolist())
        X = np.concatenate([X, p[None]]); y = np.append(y, gp.predict(p[None]))
    return out


def cmd_search(a):
    import multiprocessing as mp
    from scipy.stats import qmc
    done = [json.loads(l) for l in open(a.out)] if os.path.exists(a.out) else []
    start = [k[1] for k in KNOWN] + qmc.scale(qmc.Sobol(6, seed=a.seed).random(64), -LIM, LIM)[:a.initial].round(4).tolist()
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    t0 = time.time()

    def record(r):
        done.append(r)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(r) + "\n")
        b = max(done, key=lambda d: d["rho"]); u = [d["rho"] for d in done if d["n"] == 0]
        print(f"  {len(done):4d} {r['how']:5s} {np.round(r['x'], 2)}  fit {r['rho']:.5f} held {r['held']:.5f} | best "
              f"{b['rho']:.5f} (n {b['n']}) uniform {u[0] if u else float('nan'):.5f}  "
              f"[{r['t_imp']}/{r['t_fft']}/{r['t_solve']} s; {(time.time() - t0) / 60:.0f} min]", flush=True)

    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.nvert, a.maxfun)) as pool:
        have = {d["n"] for d in done}
        for r in pool.imap_unordered(_score, [(i, "start", x) for i, x in enumerate(start) if i not in have]):
            record(r)
        while len(done) < a.evals:
            n = len(done)
            jobs = [(n + i, "bo", x) for i, x in enumerate(propose(done, a.workers, n))]
            for r in pool.imap_unordered(_score, jobs):
                record(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("check", "solvecheck", "rank", "search"))
    ap.add_argument("--nvert", type=int, default=600)
    ap.add_argument("--maxfun", type=int, default=60)
    ap.add_argument("--evals", type=int, default=250)
    ap.add_argument("--initial", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4, help="candidates scored at once, one thread each")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/framing/sessions/logs/1/search.jsonl"))
    a = ap.parse_args()
    dict(check=cmd_check, solvecheck=cmd_solvecheck, rank=cmd_rank, search=cmd_search)[a.cmd](a)


if __name__ == "__main__":
    main()
