"""Markdown tables for 5_results.md, from the committed csv files in this folder."""
import csv, os
H = os.path.dirname(os.path.abspath(__file__))
NICE = dict(LGN_V1="visual (V1)", MGv_A1="auditory (A1)", VPL_S1="somatosensory (S1)", VPI_S2="S2 / insula",
            VPMpc_taste="taste", olfactory="olfactory", AVAM_retrospl="retrosplenial", amygdala="amygdalocortical")
R = list(csv.DictReader(open(f"{H}/zones_path_nobp_sm6_s3_box.csv")))
f = lambda r, k: float(r[k])
def m(r, k, fmt):
    x, lo, hi = (f(r, f"{k}_{s}") for s in ("fitted", "ctl_min", "ctl_max"))
    s = fmt.format(x); return f"**{s}**" if (x < lo or x > hi) else s
print("| group (pieces) | | share of input power | size | size, control range | distance, mm | push, near | push, far | overlap, near | overlap, far |\n|---|---|---|---|---|---|---|---|---|---|")
for r in R:
    for b in ("slow", "fast"):
        print(f"| {NICE[r['group']] + ' (' + r['pieces'] + ')' if b == 'slow' else ''} | {b} | {f(r, 'power_' + b):.0%} | {m(r, 'size_' + b, '{:.0%}')} | "
              f"{f(r, f'size_{b}_ctl_min'):.0%}–{f(r, f'size_{b}_ctl_max'):.0%} | {f(r, f'dist_{b}_fitted'):.0f} | "
              + " | ".join(m(r, f"{k}_{q}_{b}", "{:+.2f}") for k in ("push", "overlap") for q in ("near", "far")) + " |")
print()
P = list(csv.DictReader(open(f"{H}/parcels_all_solutions.csv")))
L = ("reference", "other_start", "other_solver")
C = ["size_slow", "size_fast", "overlap_slow", "overlap_fast", "up_slow", "up_fast"]
print("| parcel (pieces) | group | size, slow | size, fast | overlap, slow | overlap, fast | up-gradient, slow | up-gradient, fast |\n|---|---|---|---|---|---|---|---|")
for r in P:
    cell = []
    for c in C:
        x = float(r[f"{c}_reference"]); v = [r[f"{c}_{l}_vs_ctl"] for l in L]
        s = f"{x:.0%}" if c.startswith("size") else f"{x:+.2f}" if c.startswith("over") else f"{x:+.3f}"
        n = v.count(v[0]) if v[0] != "within" else 0
        cell.append(s + (f" {'↑' if v[0] == 'above' else '↓'}{n}" if n else ""))
    print(f"| {r['parcel']} ({r['pieces']}) | {r['pathway']} | " + " | ".join(cell) + " |")
