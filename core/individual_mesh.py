"""One person's cortical sheet on the fsaverage5 vertices, as a solver mesh.

Each person's surface is read at the fsaverage5 vertices by barycentric interpolation on their
own registration sphere (lh.sphere.reg), so vertex i is the same anatomical place in everyone
and the medial-wall cut, the labels, the input pieces and the target carry over by index. The
triangulation is fsaverage5's; the positions are the person's inflated surface. The metric is
then built exactly as mesh_cache.load_cortex builds fsaverage's: intrinsic Delaunay flips,
intrinsic lengths, dual edges and areas.

Surfaces live outside the repository (--root, default /home/user/rbc/surf/<name>/lh.*), and the
built meshes go in data/cache, which git ignores.

  python core/individual_mesh.py            # build and check s01-s10 against fsaverage
"""
import _path  # noqa: F401
import argparse, os
import numpy as np
from collections import defaultdict

import mesh_cache as mc
from surf_ops import SurfaceMesh, load_fsaverage, load_glasser, submesh
from intrinsic_delaunay import intrinsic_delaunay, cotan_from_lengths
from paths import ANNOT, CACHE

ROOT = "/home/user/rbc/surf"


def build_cortex(name, V, F, verbose=True):
    """A Cortex from full-sphere positions V (10242, 3) on fsaverage5's faces F, cached under
    cortex_<name>.npz. The same steps as mesh_cache.load_cortex."""
    lab, names = load_glasser(ANNOT, len(V))
    Vc, Fc, old = submesh(V, F, lab > 0)
    m = SurfaceMesh(Vc, Fc)
    path = os.path.join(CACHE, f"cortex_{name}.npz")
    if os.path.exists(path) and np.array_equal(np.load(path)["Vc"], Vc):
        z = np.load(path)
        edges, d, l, A, bnd, F2, ta = (z[k] for k in
                                       ("edges", "d", "l", "A", "bnd", "F2", "tri_area"))
    else:
        L0 = {(int(a), int(b)): float(np.linalg.norm(Vc[a] - Vc[b])) for a, b in m.E}
        F2, Lg, nflip = intrinsic_delaunay(Fc.tolist(), L0)
        edges, d, w, areav = cotan_from_lengths(F2, Lg)
        l = w * d
        A = np.zeros(m.nV)
        for k, v in areav.items():
            A[k] = v
        cnt = defaultdict(int)
        for t in F2:
            for a, b in ((t[1], t[2]), (t[2], t[0]), (t[0], t[1])):
                cnt[(min(a, b), max(a, b))] += 1
        bnd = np.array([cnt[tuple(int(x) for x in e)] == 1 for e in edges])
        F2 = mc._orient(F2, Vc, m.vertex_normal)
        ta = mc._heron(F2, edges, d)
        os.makedirs(CACHE, exist_ok=True)
        np.savez(path, edges=edges, d=d, l=l, A=A, bnd=bnd, F2=F2, tri_area=ta, Vc=Vc,
                 nflip=nflip)
        if verbose:
            print(f"  [{name}] built: {nflip} Delaunay flips")
    # cortical maps are per vertex, so they carry over by index; a uniform medium multiplies
    # them by zero, but fluid.map_fields still loads them under the mesh's name
    cm = os.path.join(CACHE, f"cortical_maps_{name}.npz")
    if not os.path.exists(cm):
        import shutil
        shutil.copy(os.path.join(CACHE, "cortical_maps_fsaverage5.npz"), cm)
    c = mc.Cortex()
    c.mesh, c.m, c.V, c.F = name, m, Vc, Fc
    c.lab, c.names, c.old = lab[old], names, old
    c.edges, c.d, c.l, c.A, c.bnd, c.F2, c.tri_area = edges, d, l, A, bnd, F2, ta
    c.nV = m.nV
    c.parcels = np.array(sorted(set(int(x) for x in c.lab if x > 0)))
    return c


def barycentric(Vs, Fs, X, k=60):
    """-> (face, weights) of the triangle of the unit sphere mesh (Vs, Fs) that holds each unit
    point X, by projecting along the ray through the point."""
    from scipy.spatial import cKDTree
    Vs = Vs / np.linalg.norm(Vs, axis=1, keepdims=True)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    face, W = np.full(len(X), -1), np.zeros((len(X), 3))
    best = np.full(len(X), -np.inf)
    cen = Vs[Fs].mean(1)
    _, cand = cKDTree(cen).query(X, k=k)
    for j in range(k):
        f = cand[:, j]
        M = Vs[Fs[f]].transpose(0, 2, 1)
        w = np.linalg.solve(M, X[:, :, None])[:, :, 0]
        w = w / w.sum(1, keepdims=True)
        lo = w.min(1)
        up = lo > best
        face[up], W[up], best[up] = f[up], w[up], lo[up]
    if best.min() < -1e-3:
        raise RuntimeError(f"{(best < -1e-3).sum()} points fall in no triangle "
                           f"(worst weight {best.min():.3g})")
    W = np.clip(W, 0, None)
    return face, W / W.sum(1, keepdims=True)


def resample(name, surf="inflated", root=ROOT):
    """-> (10242, 3) positions of the person's `surf` at the fsaverage5 vertices."""
    import nibabel as nib
    from nibabel.freesurfer import read_geometry
    from nilearn import datasets
    X = nib.load(datasets.fetch_surf_fsaverage("fsaverage5")["sphere_left"]).darrays[0].data
    Vs, Fs = read_geometry(os.path.join(root, name, "lh.sphere.reg"))
    face, W = barycentric(np.asarray(Vs, float), Fs.astype(np.int64), np.asarray(X, float))
    V, F = read_geometry(os.path.join(root, name, "lh." + surf))
    assert np.array_equal(F, Fs), "surface and sphere have different faces"
    return (np.asarray(V, float)[Fs[face]] * W[:, :, None]).sum(1)


def load(name, verbose=True):
    """fsaverage5; s01-s10; s01r-s10r for the same people scaled uniformly in length so that the
    sheet's area equals fsaverage's; or fsaverage5x<s> for fsaverage scaled in length by s."""
    if name == "fsaverage5":
        return mc.load_cortex(name, verbose=False)
    V, F = load_fsaverage("fsaverage5", "infl_left")
    if name.startswith("fsaverage5x"):
        return build_cortex(name, V * float(name[len("fsaverage5x"):]), F, verbose)
    if name.endswith("r"):
        own, ref = load(name[:-1], verbose=False), mc.load_cortex("fsaverage5", verbose=False)
        k = float(np.sqrt(ref.tri_area.sum() / own.tri_area.sum()))
        if verbose:
            print(f"  [{name}] lengths multiplied by {k:.4f}")
        return build_cortex(name, resample(name[:-1]) * k, F, verbose)
    return build_cortex(name, resample(name), F, verbose)


def lambda_max(c, n=60):
    """Largest eigenvalue of the discrete Laplacian the solver steps (1/mm^2), by power
    iteration: the leapfrog step is stable for c dt < 2 / sqrt(this)."""
    from scipy.sparse import coo_matrix
    i, j = c.edges.T
    w = np.where(c.bnd, 0.0, c.l / c.d)                # the solver holds rim velocities at 0
    s = 1 / np.sqrt(c.A)
    nV = c.nV
    dg = np.bincount(i, w, nV) + np.bincount(j, w, nV)
    M = coo_matrix((np.r_[-w * s[i] * s[j], -w * s[i] * s[j], dg / c.A],
                    (np.r_[i, j, np.arange(nV)], np.r_[j, i, np.arange(nV)])),
                   shape=(nV, nV)).tocsr()
    from scipy.sparse.linalg import eigsh
    return float(eigsh(M, k=1, which="LA", return_eigenvectors=False)[0])


def check(c):
    """The mesh checks, as a dict. `folded` counts triangles of the original triangulation whose
    normal opposes the mean normal of their neighbours' vertices."""
    P = c.V[c.F]
    nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    folded = int(((nrm * c.m.vertex_normal[c.F].mean(1)).sum(1) <= 0).sum())
    cen = c.V.mean(0)
    inward = float(((nrm * (P.mean(1) - cen)).sum(1) <= 0).mean())
    lm = lambda_max(c)
    return dict(loops=mc.boundary_loops(c), neg_dual=int((c.l < 0).sum()),
                neg_inside=int(((c.l < 0) & ~c.bnd).sum()), folded=folded,
                inward=inward, area=float(c.tri_area.sum()), dmin=float(c.d.min()),
                d01=float(np.percentile(c.d, 1)), dmed=float(np.median(c.d)),
                dmax=float(c.d.max()), Amin=float(c.A.min()),
                cfl=float(c.d.min() * np.sqrt(lm) / 2), stable=float(2 / np.sqrt(lm)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*",
                    default=["fsaverage5"] + [f"s{i:02d}" for i in range(1, 11)])
    a = ap.parse_args()
    print("  area and lengths are of the inflated sheet with the medial wall cut out; "
          "'stable step' is the longest distance c*dt a wave may travel per step\n")
    ref = None
    for nm in a.names:
        c = load(nm, verbose=False)
        k = check(c)
        ref = ref or (k, c)
        old = c.m.V[c.m.E[:, 0]] - c.m.V[c.m.E[:, 1]]
        r = np.linalg.norm(old, axis=1) / ref[1].m.d
        ra = c.m.tri_area / ref[1].m.tri_area
        print(f"  {nm:<12s} boundary loops {k['loops']}, negative dual edges {k['neg_dual']} "
              f"({k['neg_inside']} away from the rim), "
              f"folded faces {k['folded']}, area {k['area']:.0f} mm2 "
              f"({k['area']/ref[0]['area']:.3f} x fsaverage); edges min {k['dmin']:.3f}, 1% "
              f"{k['d01']:.2f}, median {k['dmed']:.2f}, max {k['dmax']:.2f} mm; "
              f"stable step {k['stable']:.3f} mm; edge length / fsaverage 5-95% "
              f"{np.percentile(r,5):.2f}-{np.percentile(r,95):.2f}, face area / fsaverage 5-95% "
              f"{np.percentile(ra,5):.2f}-{np.percentile(ra,95):.2f}", flush=True)
