"""torch_swe.run on one CPU core, in C, with a hand-written adjoint.

Same system, step for step, as `torch_swe.TorchSWE.step` (flux and advection terms included);
the C code is compiled on first use. A 577 s descent step at oversample 4 is 14,312 model
steps, too slow through torch autograd on a CPU to run a fit and its control in a
day. `run` takes the arguments of torch_swe.run and returns the same (frames, None, None), and
its gradient reaches the drive A, the depth H and the damping sw.sig_v / sw.sig_e.

A gradient holds the whole trajectory, 4 (nE + nV) bytes a step, 2.1 GB at 577 s; runs past
MAX_TRAJ are checkpointed instead, for one more forward pass.
Where (H + h) goes negative the frames come back as NaN, as the torch run's do soon after.

  python core/cpu_swe.py        # agreement with torch_swe: frames and every gradient
"""
import _path  # noqa: F401  - puts the sibling code folders on sys.path
import ctypes, hashlib, os, subprocess, tempfile
import numpy as np
import torch

_LIB = None
_f, _i, _d = (np.ctypeslib.ndpointer(t, flags="C") for t in (np.float32, np.int32, np.float64))


class _M(ctypes.Structure):
    _fields_ = ([(k, ctypes.c_int) for k in ("nV", "nE", "nF", "nP")]
                + [(k, ctypes.c_void_p) for k in ("Ei", "Ej", "g4", "f", "invd", "l", "invA",
                   "invAe", "mask", "vE", "tV", "vC", "invW", "Pk", "Pv", "Pw")]
                + [(k, ctypes.c_float) for k in ("nlf", "nla", "dt", "g")])


def _lib():
    global _LIB
    if _LIB is None:
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpu_swe.c")
        key = hashlib.sha1(open(src, "rb").read()).hexdigest()[:12]
        from paths import ROOT
        so = os.path.join(ROOT, "data", "cache", f"cpu_swe_{key}.so")
        if not os.path.exists(so):
            os.makedirs(os.path.dirname(so), exist_ok=True)
            tmp = tempfile.mktemp(suffix=".so", dir=os.path.dirname(so))
            subprocess.check_call(["gcc", "-O3", "-march=native", "-ffast-math",
                                   "-fno-finite-math-only", "-shared", "-fPIC", src, "-o", tmp, "-lm"])
            os.replace(tmp, so)
        L = ctypes.CDLL(so)
        P, I = ctypes.c_void_p, ctypes.c_int
        L.swe_forward.restype = ctypes.c_double
        L.swe_forward.argtypes = [P, I, I, _f, _f, I, _f, _f, _f, _f, I, I, I, _i, _f, P,
                                  ctypes.POINTER(ctypes.c_double)]
        L.swe_backward.restype = None
        L.swe_backward.argtypes = [P, I, I, I, _f, _f, I, _f, _f, _f, _f, I, I, I, _i, _f, P, _f, _d,
                                   _d, _d]
        _LIB = L
    return _LIB


def _np(t, dt=np.float32):
    return np.ascontiguousarray(t.detach().cpu().numpy() if torch.is_tensor(t) else t, dt)


def _model(sw, P, dt, g):
    """The C struct for this solver and drive, and the arrays it points at (kept alive)."""
    n = _np(sw.n_i, np.float64)
    ax = np.eye(3)[np.abs(n).argmin(1)]
    e1 = np.cross(n, ax); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(n, e1)                                   # n x e1 = e2, n x e2 = -e1
    Ei, Ej = _np(sw.Ei, np.int32), _np(sw.Ej, np.int32)
    gi, gj = _np(sw.g_i, np.float64), _np(sw.g_j, np.float64)
    dot = lambda a, b: (a * b).sum(1)
    P = _np(P)
    Pk, Pv = np.nonzero(P)
    a = dict(Ei=Ei, Ej=Ej, g4=np.stack([dot(gi, e1[Ei]), dot(gi, e2[Ei]),
                                        dot(gj, e1[Ej]), dot(gj, e2[Ej])], 1).astype(np.float32),
             f=_np(sw.f), invd=1.0 / _np(sw.d), l=_np(sw.l), invA=_np(sw.invA),
             invAe=_np(sw.invAe), mask=_np(sw.keep), Pk=Pk.astype(np.int32),
             Pv=Pv.astype(np.int32), Pw=P[Pk, Pv])
    nF = 0
    if sw.nl_adv != 0.0:
        a.update(vE=np.ascontiguousarray(_np(sw.vort_e, np.int32).T),
                 tV=np.ascontiguousarray(_np(sw.tri_v, np.int32).T),
                 vC=np.ascontiguousarray((_np(sw.vort_s) * _np(sw.vort_d)).T),
                 invW=1.0 / _np(sw.vort_wsum))
        nF = len(a["vE"])
    m = _M(nV=sw.nV, nE=sw.nE, nF=nF, nP=len(Pk), nlf=sw.nl_flux, nla=sw.nl_adv,
           dt=float(dt), g=float(g))
    for k, v in a.items():
        setattr(m, k, v.ctypes.data)
    return m, a


MAX_TRAJ = 2.5e9    # bytes of trajectory a gradient may hold; see _Run.forward
LAST = {}          # the last run's shallowest (H + h)/H and peak h/H


class _Run(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, H, sv, se, pack):
        m, arrs, save, mean, keep, need = pack
        An, Hn = _np(A), _np(H)
        de, dv = 1.0 / (1.0 + m.dt * _np(se)), 1.0 / (1.0 + m.dt * _np(sv))
        n, K = An.shape
        F = np.zeros(((n + save - 1) // save, len(keep)), np.float32)
        # A gradient needs every state. Up to MAX_TRAJ bytes they are kept; past it only the state
        # at the start of each stretch is, and backward re-runs one stretch at a time.
        w, cut = m.nE + m.nV, [0, n]
        if need and 4 * w * n > MAX_TRAJ:
            seg = max(1, int(MAX_TRAJ / (4 * w) / 4) // save) * save
            cut = [0] + list(range(1 + seg, n, seg)) + [n]
        keep_all = need and len(cut) == 2
        traj = np.empty((n + 1, w), np.float32) if keep_all else None
        u, h, lo, peak, starts = np.zeros(m.nE, np.float32), np.zeros(m.nV, np.float32), 1.0, 0.0, []
        for t0, t1 in zip(cut[:-1], cut[1:]):
            starts.append((u.copy(), h.copy()) if need else None)
            pk = ctypes.c_double()
            lo = min(lo, _lib().swe_forward(
                ctypes.byref(m), t0, t1 - t0, u, h, K, An[t0:t1], Hn, de, dv, save, mean, len(keep),
                keep, F, traj.ctypes.data if keep_all else None, ctypes.byref(pk)))
            peak = max(peak, pk.value)
            if lo < 0:
                break
        LAST.update(shallowest=lo, peak=peak)
        if lo < 0:
            F[:] = np.nan
        ctx.saved = (An, Hn, de, dv, traj, lo, cut, starts)
        ctx.pack = pack
        return torch.from_numpy(F)

    @staticmethod
    def backward(ctx, gF):
        m, arrs, save, mean, keep, _ = ctx.pack
        An, Hn, de, dv, traj, lo, cut, starts = ctx.saved
        ctx.saved = None
        gA = np.zeros_like(An)
        gH, gsv, gse = np.zeros(m.nV), np.zeros(m.nV), np.zeros(m.nE)
        if lo < 0:
            gA[:] = np.nan
        else:
            gF, (n, K), w = _np(gF), An.shape, m.nE + m.nV
            F = np.zeros_like(gF)
            lu, lh = np.zeros(m.nE, np.float32), np.zeros(m.nV, np.float32)
            buf = traj if traj is not None else np.empty((max(np.diff(cut)) + 1, w), np.float32)
            for j in range(len(cut) - 2, -1, -1):
                t0, t1 = cut[j], cut[j + 1]
                if traj is None:
                    _lib().swe_forward(ctypes.byref(m), t0, t1 - t0, *starts[j], K, An[t0:t1], Hn, de,
                                       dv, save, mean, len(keep), keep, F, buf.ctypes.data,
                                       ctypes.byref(ctypes.c_double()))
                _lib().swe_backward(ctypes.byref(m), t0, t1 - t0, n, lu, lh, K, An[t0:t1], Hn, de, dv,
                                    save, mean, len(keep), keep, gF, buf.ctypes.data, gA[t0:t1],
                                    gH, gse, gsv)
        T = lambda a: torch.from_numpy(a.astype(np.float32))
        return torch.from_numpy(gA), T(gH), T(gsv), T(gse), None


def run(sw, A, P, dt, g, H, save=1, chunk=0, keep=None, decimate="snapshot"):
    """torch_swe.run's (frames, ue, h); the final state is not returned. `chunk` is ignored."""
    T = lambda v: torch.as_tensor(v, dtype=torch.float32) if not torch.is_tensor(v) else v.float()
    A, H = T(A), T(H)
    if sw.sig_v is None:
        raise ValueError("cpu_swe expects a damped medium")
    keep = np.arange(sw.nV, dtype=np.int32) if keep is None else _np(keep, np.int32)
    m, arrs = _model(sw, P, dt, g)
    need = torch.is_grad_enabled() and any(t.requires_grad for t in (A, H, sw.sig_v, sw.sig_e))
    F = _Run.apply(A, H, sw.sig_v, sw.sig_e, (m, arrs, int(save), int(decimate == "mean"), keep, need))
    return F, None, None


def main():
    import time
    global MAX_TRAJ
    import torch_swe
    c, s, dt, g, Hf, P, A = torch_swe._setup(nsteps=250)
    s.f = np.full_like(s.f, 1 / 20.0)                       # rotation large enough to matter
    keep = np.arange(0, c.nV, 7)
    rng = np.random.default_rng(0)
    rel = lambda a, b: float(np.abs(a - b).max() / np.abs(b).max())
    for nlf, nla, mean, mult in ((0, 0, 0, 1), (1, 1, 0, 40), (1, 0, 1, 40), (0, 1, 1, 40)):
        res = []
        for eng, dty, cap in ((torch_swe, torch.float64, 0), (torch_swe, torch.float32, 0),
                              (None, torch.float32, 2.5e9), (None, torch.float32, 1.5e7)):
            MAX_TRAJ = cap
            sw = torch_swe.TorchSWE(s, dtype=dty, nl_flux=nlf, nl_adv=nla, cortex=c)
            T = lambda a: torch.tensor(np.asarray(a), dtype=dty, requires_grad=True)
            At, H = T(A * mult), T(Hf)
            sw.sig_v = T(s.sig_v); sw.sig_e = T(s.sig_e)
            t0 = time.time()
            F, _, _ = (eng.run if eng else run)(sw, At, P, dt, g, H, save=4, keep=keep,
                                                decimate="mean" if mean else "snapshot")
            w = torch.as_tensor(np.random.default_rng(1).standard_normal(F.shape), dtype=dty)
            ((F * w).sum() + 50 * (F ** 2).sum()).backward()
            res.append([F.detach().numpy()] + [q.grad.numpy() for q in (At, H, sw.sig_v, sw.sig_e)]
                       + [time.time() - t0])
        ref, t32, cc, ck = res
        print(f"flux {nlf} advection {nla} {'mean' if mean else 'snapshot'} frames, drive x{mult}: "
              f"shallowest {LAST['shallowest']:.2f}, peak h/H {LAST['peak']:.2f}")
        for k, nm in enumerate(("frames", "dA", "dH", "dsig_v", "dsig_e")):
            print(f"   {nm:7s} against float64 torch: C {rel(cc[k], ref[k]):.1e}   "
                  f"C checkpointed {rel(ck[k], ref[k]):.1e}   float32 torch {rel(t32[k], ref[k]):.1e}")
        print(f"   {len(A)} steps, forward and backward: torch float32 {t32[-1]:.2f}s, C {cc[-1]:.2f}s",
              flush=True)


if __name__ == "__main__":
    main()
