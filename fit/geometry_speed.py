"""Wave speed on each mesh, measured rather than assumed.

Twelve input pieces (the same on every mesh) are each released once as an initial bump, and the
wavefront's arrival is timed at every vertex between 15 and 90 mm away: the first step at which
|h| reaches 20% of that vertex's own maximum, as in fit/wave_speed.py. Distance is the shortest
path along that mesh's own edges, from the piece's centre. The speed is the slope of distance on
arrival time. Edge paths run a few percent longer than straight lines on the sheet, so the
measured number sits a little above the nominal one, on every mesh alike.

  python fit/geometry_speed.py fsaverage5 s01 s02
"""
import _path  # noqa: F401
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

import fluid as fl, individual_mesh as im
from geometry_fit import PIECES, medium


def speed(c, m, P, ks, seconds=5.0):
    s, dt, g, Hf = fl.build(c, m["p"], dt=m["dt"])
    i, j = c.edges.T
    G = coo_matrix((np.r_[c.d, c.d], (np.r_[i, j], np.r_[j, i])), shape=(c.nV, c.nV)).tocsr()
    D = dijkstra(G, indices=P[ks].argmax(1))
    step = m["frame_s"] / m["save"]
    n = int(seconds / step)
    out = []
    for k, d in zip(ks, D):
        h, ue = P[k].astype(np.float32).copy(), np.zeros(s.nE, np.float32)
        hist = np.empty((n, c.nV), np.float32)
        for q in range(n):
            hist[q] = np.abs(h)
            ue, h = s.step(ue, h, np.float32(dt), g, Hf)
        t = (hist >= 0.2 * hist.max(0)).argmax(0) * step
        ok = (d > 15) & (d < 90) & (t > 0) & (t < (n - 2) * step)
        b = np.polyfit(t[ok], d[ok], 1)
        out.append((b[0], np.corrcoef(t[ok], d[ok])[0, 1]))
    return np.array(out)


if __name__ == "__main__":
    ref = im.load("fsaverage5")
    P = np.asarray(np.load(PIECES, allow_pickle=True)["profiles"], np.float32)
    ks = np.random.default_rng(0).choice(len(P), 12, replace=False)
    for nm in sys.argv[1:]:
        c = im.load(nm)
        m = medium(c, ref, verbose=False)
        r = speed(c, m, P, ks)
        print(f"  {nm:<18s} nominal {m['v']:.2f} mm/s, {m['save']} steps/frame; measured front "
              f"{np.median(r[:, 0]):.1f} mm/s (quartiles {np.percentile(r[:, 0], 25):.1f}-"
              f"{np.percentile(r[:, 0], 75):.1f}), r(distance, arrival) {np.median(r[:, 1]):.3f}",
              flush=True)
