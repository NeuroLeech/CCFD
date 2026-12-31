"""Score fitted inputs in the linear and the nonlinear medium, on the same fresh draws.

Inputs: the common start, and the last saved step of each torch_fit run. Media: the graded sheet
at the reference's own map coefficients ("start") or at the ones a run ended with (torch_fit
--coef-lim frees them), each with the nonlinear terms off and on. Draws use seeds from 100, which neither
the descent nor its evaluations used, and every combination gets the same ones.

  python analysis/nl_swap.py --ref grclip100_nolag --runs nonlinear=<tag>,linear=<tag> \
      --grading start --amp 3e-3 --ld 100 --draws 8 --out swap_15x_start
"""
import _path  # noqa: F401  - puts the sibling code folders on sys.path
import argparse, glob, os, re
import numpy as np
import torch

from mesh_cache import load_cortex
from paths import RESULTS, ROOT
import cpu_swe, fc_score, torch_fit

LOGS = os.path.join(ROOT, "docs/framing/sessions/logs/2")


def last_dump(tag):
    fs = glob.glob(os.path.join(RESULTS, f"torchfit_{tag}_it*.npz"))
    return max(fs, key=lambda f: int(re.search(r"_it(\d+)\.npz$", f).group(1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", required=True)
    ap.add_argument("--runs", default="", help="label=tag,label=tag")
    ap.add_argument("--grading", default="start", help="start, or one of the labels in --runs")
    ap.add_argument("--amp", default="3e-3", help="drive strengths, comma-separated")
    ap.add_argument("--ld", type=float, default=None)
    ap.add_argument("--coef-lim", type=float, default=0.45, dest="coef_lim")
    ap.add_argument("--seconds", type=float, default=577.0)
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--first-seed", type=int, default=100, dest="first_seed")
    ap.add_argument("--speed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref = torch_fit.load_reference(a.ref)
    c = load_cortex("fsaverage5", verbose=False)
    t = fc_score.FCTarget(c, fc_path=ref["fc_path"], centre="double", verbose=False)
    amps = [float(v) for v in a.amp.split(",")]
    fit = torch_fit.Fit(ref, c, t, a.seconds, device="cpu", amp=amps[0], nl_flux=1.0, nl_adv=1.0,
                        Ld=a.ld, speed=a.speed, engine="c")
    runs = dict(r.split("=") for r in a.runs.split(",") if r)
    G = {"start": torch_fit.warm_start(ref["S"], fit.dtype, "cpu").detach()}
    for lab, tag in runs.items():
        G[lab] = torch.tensor(np.load(last_dump(tag))["G"], dtype=torch.complex64)
    fit.init_medium(0.0, coef_lim=a.coef_lim)
    if a.grading != "start":
        torch_fit.restore_medium(fit, np.load(last_dump(runs[a.grading])))
    seeds = range(a.first_seed, a.first_seed + a.draws)
    out = open(os.path.join(LOGS, a.out + ".txt"), "w")

    def say(s):
        print(s, flush=True); out.write(s + "\n"); out.flush()
    say(f"ref {a.ref}, runs {a.runs}, sheet graded as {a.grading}, Ld {fit.p['Ld']:g}, {a.seconds:g} s, "
        f"seeds {seeds[0]}-{seeds[-1]}")
    say("input | drive rms per step | terms | mean score, sd over draws | shallowest (H+h)/H | each draw")
    for amp in amps:
        fit.amp = amp
        for lab, g in G.items():
            for on in (0.0, 1.0):
                if not on and amp != amps[0]:
                    continue                       # the linear score does not depend on strength
                fit.sw.nl_flux = fit.sw.nl_adv = on
                v, lo = [], 1.0
                for sd in seeds:
                    try:
                        v.append(fit.realised(g, seeds=(sd,))[0])
                    except (ValueError, np.linalg.LinAlgError):
                        v.append(np.nan)
                    lo = min(lo, cpu_swe.LAST["shallowest"])
                say(f"{lab:10s} | {amp:.4g} | {'nonlinear' if on else 'linear   '} | {np.nanmean(v):+.4f} "
                    f"{np.nanstd(v):.4f} | {lo if on else np.nan:.2f} | "
                    + " ".join(f"{x:+.4f}" for x in v))


if __name__ == "__main__":
    main()
