"""Export one demonstration for Blender: the surface, and per-vertex CSV files over one cycle.

The surface is the sheet the waves run on: fsaverage5 inflated left hemisphere, medial wall
removed (9,374 vertices), in mm. Row n of every per-vertex CSV is vertex n of surface.ply.

  surface.ply   the mesh
  regions.csv   rows = vertices, columns = the 100 input pieces (weight 0-1 of each piece
                at each vertex; 0 away from it)
  drive.csv     rows = vertices, columns = time points over one cycle: the input drive
  medium.csv    rows = vertices, columns = the same time points: the wave on the sheet
                (depth above or below rest)
  marks.csv     rows = vertices: target patches and the pieces switched on, as 0/1
  pieces.csv    one row per input piece: on or off, strength, timing
  README.txt    what is in each file, units, and the scenario

Each scenario is a steady state at one frequency, as in viz/demo_steering.py, so one cycle
loops without a seam: drive(t) = Re(q e^{i 2 pi f t}), medium(t) = Re(h e^{i 2 pi f t}).

  python viz/export_blender.py far1
"""
import _path  # noqa: F401
import os, re, argparse, shutil
import numpy as np

from paths import RESULTS
import demo_steering as ds

OUT = os.path.join(RESULTS, "blender")


def scenario_far1(ctx, a):
    """demo_steering far, first column: the input pieces on the lateral surface, all at
    strength 1, each delayed by its own travel time to target 1, so every wave arrives
    there in step. Same drive as demo_far."""
    fi, hz = ctx.at(a.hz)
    sel = np.flatnonzero(ctx.facing > 0.5)
    tg = ds._pick_targets(ctx, a.min_dist)[:2]
    z = np.zeros(ctx.K, complex)
    z[sel] = np.exp(-1j * np.angle(ctx.H[fi][tg[0], sel]))
    marks = {"target1": ctx.patch(tg[0])["pv"], "target2": ctx.patch(tg[1])["pv"]}
    text = (f"At a distance: the {len(sel)} input pieces on the lateral surface (the ones on the "
            f"medial surface are off), all at the same strength. Each is delayed by its own "
            f"travel time to target 1, a patch at least {a.min_dist:.0f} mm from any input, so "
            f"that every piece's wave arrives there in step. Target 2 is marked for comparison: "
            f"it is the target of the second column of the 'far' demonstration, not of this "
            f"drive. Target 1 centre: vertex {tg[0]}; target 2 centre: vertex {tg[1]}.")
    return fi, hz, z, marks, text


SCENARIOS = {"far1": scenario_far1}


def write_ply(path, V, F):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\ncomment fsaverage5 inflated left hemisphere, medial "
                "wall removed; mm\n")
        f.write(f"element vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
        np.savetxt(f, V, fmt="%.4f")
        np.savetxt(f, np.c_[np.full(len(F), 3), F], fmt="%d")


def write_csv(path, header, M, fmt="%.5f"):
    if fmt.endswith("f"):                  # no "-0.00000": round, then -0.0 + 0.0 = 0.0
        M = np.round(M, int(fmt[2:-1])) + 0.0
    np.savetxt(path, M, fmt=fmt, delimiter=",", header=",".join(header), comments="")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scenario", choices=sorted(SCENARIOS))
    ap.add_argument("--tag", default="nobp_sm6_s3_box")
    ap.add_argument("--hz", type=float, default=0.25)
    ap.add_argument("--min-dist", type=float, default=40.0, dest="min_dist")
    ap.add_argument("--steps", type=int, default=48, help="time points per cycle")
    a = ap.parse_args()

    ctx = ds.Ctx(a.tag)
    fi, hz, z, marks, text = SCENARIOS[a.scenario](ctx, a)
    md = ctx.field(fi, z)
    T, om = 1.0 / hz, 2 * np.pi * hz
    t = np.arange(a.steps) * T / a.steps
    ph = np.exp(1j * om * t)[None, :]
    drive = np.real(md["q"][:, None] * ph)
    hscale = float(np.percentile(np.abs(md["h"])[ctx.vis], 99.5))
    medium = np.real(md["h"][:, None] * ph) / hscale

    # piece names as CSV headers and Blender attribute names: four contain a comma
    # ("VIP1v,s_0"), so anything but letters, digits and _ becomes _
    names = [re.sub(r"[^A-Za-z0-9_]", "_", t) for t in ctx.tags]
    assert len(set(names)) == len(names)
    out = os.path.join(OUT, a.scenario)
    os.makedirs(out, exist_ok=True)
    nV = ctx.c.nV
    write_ply(os.path.join(out, "surface.ply"), ctx.S.V, ctx.c.F)
    write_csv(os.path.join(out, "regions.csv"), names, ctx.P.T, fmt="%.4f")
    cols = [f"t{n}" for n in range(a.steps)]
    write_csv(os.path.join(out, "drive.csv"), cols, drive)
    write_csv(os.path.join(out, "medium.csv"), cols, medium)
    on = np.abs(z) > 0
    mk = {k: np.isin(np.arange(nV), v).astype(int) for k, v in marks.items()}
    mk["input_on"] = (ctx.P[on].max(0) > 0).astype(int) if on.any() else np.zeros(nV, int)
    write_csv(os.path.join(out, "marks.csv"), list(mk), np.c_[tuple(mk.values())], fmt="%d")
    phase = np.angle(z)
    delay = np.where(on, np.mod(-phase, 2 * np.pi) / om, 0.0)
    with open(os.path.join(out, "pieces.csv"), "w") as f:
        f.write("piece,column,on,strength,delay_s,phase_rad\n")
        for k, nm in enumerate(names):
            f.write(f"{nm},{k},{int(on[k])},{abs(z[k]):.4f},{delay[k]:.4f},{phase[k]:.4f}\n")

    with open(os.path.join(out, "README.txt"), "w") as f:
        f.write(f"""Scenario '{a.scenario}' for Blender. Made by viz/export_blender.py (medium {a.tag}).

{text}

The medium: the uniform 3x sheet (wave speed 4.5 mm/s, decay 8.33 s), driven at {hz:.4f} Hz,
one cycle = {T:.3f} s. Nothing is fitted. This is the steady state: every vertex moves as a
sine wave at this frequency, so the {a.steps} time points cover one cycle and loop without a
seam (t{a.steps - 1} runs straight back into t0). Time point n is at t = n x {T / a.steps:.4f} s.

Files. Row n of every per-vertex CSV is vertex n of surface.ply ({nV} vertices, {len(ctx.c.F)}
triangles). Each CSV has one header row.
  surface.ply   fsaverage5 inflated left hemisphere, medial wall removed, in mm (Blender
                will read mm as metres: scale by 0.001 if you want real size). This is the
                surface the waves were computed on.
  regions.csv   one column per input piece (100), named as in pieces.csv. Value = that
                piece's weight at the vertex, 0-1 (1 inside the piece, tapering at its edge,
                0 elsewhere). Names keep only letters, digits and _ (so "VIP1v,s_0"
                becomes VIP1v_s_0).
  drive.csv     columns t0..t{a.steps - 1}. The input at each vertex: the sum over pieces of
                weight x strength x cos(2 pi f t - 2 pi f delay). Peak 1. Zero off the pieces.
  medium.csv    columns t0..t{a.steps - 1}. The wave: depth above (+) or below (-) rest. Scaled
                so that the 99.5th percentile of the wave's amplitude over the lateral
                surface is 1 (divided by {hscale:.4g}). The medium is linear, so the absolute
                size means nothing; the pattern and timing are exact.
  marks.csv     0/1 per vertex: target1, target2 (10 mm patches), input_on (vertices inside
                any piece that is switched on).
  pieces.csv    one row per piece: name, its column in regions.csv (0-based), on (0/1),
                strength, delay in s (0 to one cycle), phase in rad. Piece k's drive is
                strength x cos(2 pi f t + phase).

In Blender: the CSV importer (File > Import, or the Import CSV node in Geometry Nodes) makes
a point cloud with one point per row and one attribute per column, named by the header. To
put a column on the surface, in a Geometry Nodes tree on the surface object use Sample Index
(Geometry = the CSV points, Value = Named Attribute with the column name, Index = Index) and
store the result as an attribute of the mesh. Columns are named t0, t1, ... without zero
padding, so the name for frame n can be built as "t" + (n mod {a.steps}). Do not merge
vertices or remesh the surface: the row order must stay matched to the vertex order.
""")
    print(f"wrote {os.path.relpath(out, os.path.dirname(RESULTS))}: {nV} vertices, {a.steps} time points, "
          f"{int(on.sum())} pieces on, {hz:.4f} Hz")
    zp = shutil.make_archive(os.path.join(OUT, f"blender_{a.scenario}"), "zip", out)
    print(f"wrote {os.path.relpath(zp, os.path.dirname(RESULTS))}")


if __name__ == "__main__":
    main()
